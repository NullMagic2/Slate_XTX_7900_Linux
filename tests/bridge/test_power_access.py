"""Compile the active-only sensor access path against a mock runtime PM core."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

source = (Path(__file__).resolve().parents[2] / "kernel/power.rs").read_text()
def block(start, end):
    at = source.index(start)
    return source[at:source.index(end, at)]

program = r'''
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
#[derive(Clone,Copy,Debug,PartialEq)]
enum Error { Busy, NoDevice }
impl Error { fn from_errno(n: i64) -> Self { assert_eq!(n, -19); Self::NoDevice } }
type Result<T> = std::result::Result<T, Error>;
struct Slot { attached: AtomicBool, runpm: AtomicBool, runtime_suspended: AtomicBool }
static SLOTS: [Slot;1] = [Slot { attached: AtomicBool::new(true), runpm: AtomicBool::new(true),
    runtime_suspended: AtomicBool::new(false) }];
static STATUS: AtomicI32 = AtomicI32::new(0);
static REFS: AtomicI32 = AtomicI32::new(0);
static LOCKED: AtomicBool = AtomicBool::new(false);
struct KernelProbe { pdev:u64 }
struct ProbedDevice;
fn index_of(cookie:u64) -> Option<usize> { (cookie == 1).then_some(0) }
fn with_device<T>(_:usize,f:impl FnOnce(&mut KernelProbe,&mut ProbedDevice)->T)->Option<T> {
    assert!(!LOCKED.swap(true, Ordering::SeqCst));
    let value = f(&mut KernelProbe{pdev:42},&mut ProbedDevice);
    LOCKED.store(false, Ordering::SeqCst);
    Some(value)
}
unsafe fn slate_xtx_bridge_runpm_get_if_active(p:u64)->i32 {
    assert_eq!(p,42);
    assert!(LOCKED.load(Ordering::SeqCst));
    let n=STATUS.load(Ordering::SeqCst);
    if n>0 { REFS.fetch_add(1,Ordering::SeqCst); }
    n
}
unsafe fn slate_xtx_bridge_runpm_put(p:u64) {
    assert_eq!(p,42);
    assert_eq!(REFS.fetch_sub(1,Ordering::SeqCst),1);
}
unsafe fn slate_xtx_bridge_monotonic_ms()->u64 { 12 }
''' + block('pub(crate) struct AwakeGuard', '    pub(crate) fn take(') + '}\n' + block('impl Drop for AwakeGuard','/// After interrupt service') + block('fn with_power<R>', '/// A power sysfs read') + r'''
fn main() {
    use Ordering::SeqCst;
    let deny = || with_power::<()>(1, |_,_,_| panic!("access while unavailable"));
    assert_eq!(deny(),Err(Error::Busy));
    STATUS.store(-19,SeqCst);
    assert_eq!(deny(),Err(Error::NoDevice));
    STATUS.store(1,SeqCst);
    for result in [Ok(()),Err(Error::NoDevice)] {
        assert_eq!(with_power(1, |_,_,_| { assert_eq!(REFS.load(SeqCst),1); result }),result);
        assert_eq!(REFS.load(SeqCst),0);
    }
    SLOTS[0].runtime_suspended.store(true,SeqCst);
    assert_eq!(deny(),Err(Error::Busy));
    SLOTS[0].runtime_suspended.store(false,SeqCst);
    SLOTS[0].runpm.store(false,SeqCst);
    assert_eq!(with_power(1, |_,_,_| Ok(REFS.load(SeqCst))),Ok(0));
    SLOTS[0].attached.store(false,SeqCst);
    assert_eq!(deny(),Err(Error::Busy));
}
'''
with TemporaryDirectory() as d:
    binary = Path(d)/"check"
    subprocess.run(["rustc","--edition=2021","-","-o",binary],input=program,text=True,check=True)
    subprocess.run([binary],check=True)
print("PASS active-only reads, balanced PM references, suspended and detached access")
