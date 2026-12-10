//! Module: tests::core::owners
//! Purpose: unit suite for bridge-object owners and their live counters.
//! Created: 2026-12-09
//! Architecture: links the hosted slate_xtx crate; selected with test.sh core:unit owners.
//! Tests share global counters, so each takes the SERIAL lock.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use slate_xtx::owners::{
    live_count, next_leak, next_scoped_leak, scoped_count, write_report, BridgeObject, OwnerKind, MAX_SCOPES,
    OWNER_KINDS,
};

static SERIAL: Mutex<()> = Mutex::new(());
static RELEASED: AtomicU64 = AtomicU64::new(0);

fn count_release(_kind: OwnerKind, _handle: u64) {
    RELEASED.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn owner_counts_while_alive_and_releases_once() {
    let _serial = SERIAL.lock().unwrap();
    let before = RELEASED.load(Ordering::SeqCst);

    let owner = BridgeObject::adopt(OwnerKind::BarMapping, 42, count_release);
    assert_eq!(live_count(OwnerKind::BarMapping), 1);
    assert_eq!(owner.handle(), 42);
    assert_eq!(next_leak(0).map(|leak| leak.1), Some(OwnerKind::BarMapping));

    drop(owner);

    assert_eq!(live_count(OwnerKind::BarMapping), 0);
    assert_eq!(RELEASED.load(Ordering::SeqCst), before + 1);
    assert_eq!(next_leak(0), None);
}

#[test]
fn every_kind_has_a_distinct_name() {
    let mut names: Vec<_> = OWNER_KINDS.iter().map(|kind| kind.name()).collect();
    names.sort();
    names.dedup();

    assert_eq!(names.len(), OWNER_KINDS.len());
}

#[test]
fn td01_device_scopes_count_their_own_owners() {
    let _serial = SERIAL.lock().unwrap();

    let first = BridgeObject::adopt(OwnerKind::WorkItem, 7, count_release).in_scope(Some(1));
    let second = BridgeObject::adopt(OwnerKind::WorkItem, 8, count_release).in_scope(Some(2));
    let global = BridgeObject::adopt(OwnerKind::WorkItem, 9, count_release).in_scope(None);
    let beyond = BridgeObject::adopt(OwnerKind::WorkItem, 10, count_release).in_scope(Some(MAX_SCOPES));

    assert_eq!(first.scope(), Some(1));
    assert_eq!(global.scope(), None);
    assert_eq!(beyond.scope(), None, "an unknown scope stays module-wide");
    assert_eq!(live_count(OwnerKind::WorkItem), 4);
    assert_eq!((scoped_count(1, OwnerKind::WorkItem), scoped_count(2, OwnerKind::WorkItem)), (1, 1));
    assert_eq!(next_scoped_leak(1, 0).map(|leak| leak.1), Some(OwnerKind::WorkItem));

    // Device 1 goes: its scope is clean while device 2 keeps its own object.
    drop(first);
    assert_eq!(next_scoped_leak(1, 0), None);
    assert_eq!(scoped_count(2, OwnerKind::WorkItem), 1);

    let mut report = String::new();
    write_report(&mut report).unwrap();
    assert!(report.starts_with("kind live created dev0 dev1 dev2 dev3\n"));
    assert!(report.lines().any(|line| line.starts_with("work_item 3 ") && line.ends_with(" 0 0 1 0")));

    drop((second, global, beyond));
    assert_eq!(scoped_count(2, OwnerKind::WorkItem), 0);
    assert_eq!(next_leak(0), None);
}
