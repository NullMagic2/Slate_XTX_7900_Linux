#!/usr/bin/env python3
"""Module: kernel.check_stack
Purpose: fail the build when a Rust entry point can exceed the kernel stack budget.
Created: 2026-12-09
Architecture: build.sh runs this on kernel/rust_core.o and tests/build runs it on
fixture objects. It reads objdump disassembly, sums each function's frame and walks
calls from every SLATE_RUST_EXPORT entry point named in bridge.h. An indirect call
is charged the deepest direct chain of any function whose address the object takes.
"""

import argparse
import os
import re
import subprocess
import sys

# Budget for Rust frames below one bridge entry; the rest of the 16 KiB kernel
# stack belongs to the caller and to interrupts that land on the same stack.
STACK_BUDGET_BYTES = 10 * 1024

# Every x86_64 call pushes an 8-byte return address, and each push adds 8 bytes.
RETURN_ADDRESS_BYTES = 8
PUSH_BYTES = 8

FUNCTION_RE = re.compile(r"^[0-9a-f]+ <(?P<name>[^>]+)>:$")
INSTRUCTION_RE = re.compile(r"^\s+(?P<address>[0-9a-f]+):\s+(?P<text>\S.*)$")
RELOCATION_RE = re.compile(r"^\s+(?P<address>[0-9a-f]+): R_X86_64_\w+\s+(?P<symbol>[^+\-\s]+)")
READELF_RELOCATION_RE = re.compile(r"^[0-9a-f]+\s+[0-9a-f]+\s+R_X86_64_\w+\s+[0-9a-f]+\s+(?P<symbol>[^+\s]+)")
SUB_RSP_RE = re.compile(r"^sub\s+\$0x(?P<size>[0-9a-f]+),%rsp$")
SUB_R11_RE = re.compile(r"^sub\s+\$0x(?P<size>[0-9a-f]+),%r11$")
TARGET_RE = re.compile(r"<(?P<symbol>[^>+]+)(\+0x[0-9a-f]+)?>")
FUNCTION_SECTION_PREFIX = ".text."
EXPORT_RE = re.compile(r"^SLATE_RUST_EXPORT .*\b(slate_xtx_[a-z0-9_]*)\(")

RETPOLINE_THUNK_PREFIX = "__x86_indirect_thunk_"

# Name of the pseudo-callee that stands for every indirect call site.
INDIRECT = "<indirect call>"


class Function:
    """Frame size, direct callees and indirect call count of one function."""

    def __init__(self, name):
        self.name = name
        self.frame = RETURN_ADDRESS_BYTES
        self.callees = []
        self.indirect_calls = 0
        self.probe_loop = False


def run(arguments):
    """Runs a binutils command and returns its output lines."""
    # Section headers are matched in English, so binutils must not be localised.
    environment = dict(os.environ, LC_ALL="C")
    result = subprocess.run(arguments, check=True, capture_output=True, text=True, env=environment)

    return result.stdout.splitlines()


def function_name(symbol):
    """Maps a section symbol such as .text.foo to the function foo."""
    if symbol.startswith(FUNCTION_SECTION_PREFIX):
        return symbol[len(FUNCTION_SECTION_PREFIX):]

    return symbol


def add_instruction(function, text):
    """Updates the frame for one instruction; returns a pending call or None."""
    mnemonic = text.split()[0]

    if mnemonic == "push":
        function.frame += PUSH_BYTES
        return None

    if text.startswith("mov") and text.endswith("%rsp,%r11"):
        # LLVM's inline stack probe for big frames: the size goes into r11 and a
        # loop then touches each page with sub $0x1000,%rsp, which is not extra.
        function.probe_loop = True
        return None

    probe_size = SUB_R11_RE.match(text)
    if probe_size and function.probe_loop:
        function.frame += int(probe_size.group("size"), 16)
        return None

    sub = SUB_RSP_RE.match(text)
    if sub:
        if not function.probe_loop:
            function.frame += int(sub.group("size"), 16)
        return None

    if mnemonic in ("call", "jmp"):
        if "*" in text:
            if mnemonic == "call":
                function.indirect_calls += 1
            return None

        # A following relocation may replace this target; a jump that stays inside
        # the function is a branch and flush drops it.
        target = TARGET_RE.search(text)

        return (mnemonic, target.group("symbol") if target else None)

    return None


def flush(function, pending):
    """Records a call once its target is known."""
    if pending is None:
        return

    target = function_name(pending[1]) if pending[1] else None

    # Retpoline kernels route every indirect call through a direct thunk call.
    if target and target.startswith(RETPOLINE_THUNK_PREFIX):
        function.indirect_calls += 1
        return

    if target and target != function.name and not target.startswith("."):
        function.callees.append(target)


def parse(lines):
    """Builds a Function per symbol and the set of address-taken symbols in code."""
    functions = {}
    taken = set()
    current = None
    pending = None

    for line in lines:
        header = FUNCTION_RE.match(line)
        if header:
            if current is not None:
                flush(current, pending)
            current = Function(header.group("name"))
            functions[current.name] = current
            pending = None
            continue

        if current is None:
            continue

        relocation = RELOCATION_RE.match(line)
        if relocation:
            symbol = relocation.group("symbol")
            if pending is not None:
                # The relocation names the real target of the call just seen.
                flush(current, (pending[0], symbol))
                pending = None
            else:
                # Any other reference to a function, such as a lea, takes its address.
                taken.add(function_name(symbol))
            continue

        instruction = INSTRUCTION_RE.match(line)
        if not instruction:
            continue

        flush(current, pending)
        pending = add_instruction(current, instruction.group("text"))

    if current is not None:
        flush(current, pending)

    return functions, taken


def data_references(path):
    """Symbols referenced from data sections, such as trait object vtables."""
    symbols = set()
    in_text_section = False

    for line in run(["readelf", "-rW", path]):
        if line.startswith("Relocation section"):
            in_text_section = "'.rela.text" in line
            continue

        match = READELF_RELOCATION_RE.match(line)
        if match and not in_text_section:
            symbols.add(function_name(match.group("symbol")))

    return symbols


def deepest(name, functions, active, memo, indirect_cost):
    """Returns (bytes, path) for the deepest chain from name."""
    if name in memo:
        return memo[name]

    function = functions.get(name)
    if function is None:
        # A bridge callback or kernel export: its frame is charged to C, not Rust.
        return (0, [name])

    if name in active:
        raise RecursionError(" -> ".join(active + [name]))

    active.append(name)
    best = (0, [])

    for callee in function.callees:
        candidate = deepest(callee, functions, active, memo, indirect_cost)
        if candidate[0] > best[0]:
            best = candidate

    if function.indirect_calls and indirect_cost[0] > best[0]:
        best = indirect_cost

    active.pop()
    memo[name] = (function.frame + best[0], [name] + best[1])

    return memo[name]


def indirect_target_cost(functions, taken):
    """Deepest direct-only chain among address-taken functions, charged per indirect call."""
    memo = {}
    best = (0, [INDIRECT])

    for name in sorted(taken):
        if name not in functions:
            continue

        try:
            size, path = deepest(name, functions, [], memo, (0, []))
        except RecursionError:
            continue

        if size > best[0]:
            best = (size, [INDIRECT] + path)

    return best


def exported_entries(header):
    """Reads the Rust entry points from the SLATE_RUST_EXPORT markers."""
    with open(header, encoding="utf-8") as stream:
        return [match.group(1) for match in map(EXPORT_RE.match, stream) if match]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("object")
    parser.add_argument("header")
    parser.add_argument("--budget", type=int, default=STACK_BUDGET_BYTES)
    arguments = parser.parse_args()

    functions, taken = parse(run(["objdump", "-dr", "--no-show-raw-insn", arguments.object]))
    taken |= data_references(arguments.object)
    indirect_cost = indirect_target_cost(functions, taken)
    entries = exported_entries(arguments.header)
    memo = {}
    failed = False

    for entry in entries:
        if entry not in functions:
            print(f"error: entry point {entry} is missing from {arguments.object}", file=sys.stderr)
            failed = True
            continue

        try:
            size, path = deepest(entry, functions, [], memo, indirect_cost)
        except RecursionError as error:
            print(f"error: recursion reachable from {entry}: {error}", file=sys.stderr)
            failed = True
            continue

        heaviest = max((functions[name] for name in path if name in functions), key=lambda item: item.frame)
        status = "ok" if size <= arguments.budget else "OVER BUDGET"
        print(f"stack: {entry} {size} bytes ({status}); largest frame {heaviest.frame} in {heaviest.name}")

        if size > arguments.budget:
            print(f"error: {entry} can use {size} bytes of stack, budget {arguments.budget}", file=sys.stderr)
            print("  path: " + " -> ".join(path), file=sys.stderr)
            failed = True

    indirect = sum(function.indirect_calls for function in functions.values())
    if indirect:
        print(f"stack: {indirect} indirect calls, each charged {indirect_cost[0]} bytes "
              f"(deepest of {len(taken & functions.keys())} address-taken functions)")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
