"""Run amdgpu_vm_init's error cleanup with a mock root and the actual source statements."""
from pathlib import Path
import subprocess
import sys
import tempfile

source = Path(sys.argv[1]).read_text()
cleanup = source.split("int amdgpu_vm_init(", 1)[1].split("error_free_root:", 1)[1]
cleanup = cleanup[cleanup.index("amdgpu_vm_pt_free_root("):cleanup.index("error_free_delayed:")]
program = """
#include <stdio.h>
#include <stdlib.h>
struct bo { int refs, locked; };
struct vm { struct { struct bo *bo; } root; };
static void amdgpu_bo_unref(struct bo **p) {
    if (!*p || --(*p)->refs < 0) abort();
    *p = NULL;
}
static void amdgpu_vm_pt_free_root(void *adev, struct vm *vm) {
    (void)adev;
    if (!vm->root.bo->locked) abort();
    amdgpu_bo_unref(&vm->root.bo);
}
static void amdgpu_bo_unreserve(struct bo *bo) {
    if (!bo) { fputs("NULL root passed to unreserve\\n", stderr); exit(1); }
    if (!bo->locked || bo->refs != 1) abort();
    bo->locked = 0;
}
int main(void) {
    struct bo buffer = {2, 1};
    struct vm state = {{&buffer}}, *vm = &state;
    struct bo *root_bo = &buffer;
    void *adev = NULL;
""" + cleanup + """
    if (buffer.locked || buffer.refs || vm->root.bo || root_bo) return 2;
    puts("PASS root unlocked and both references released");
    return 0;
}
"""
with tempfile.TemporaryDirectory() as work:
    binary = Path(work) / "cleanup"
    subprocess.run(["cc", "-Wall", "-Werror", "-x", "c", "-", "-o", binary],
                   input=program, text=True, check=True)
    sys.exit(subprocess.run([binary]).returncode)
