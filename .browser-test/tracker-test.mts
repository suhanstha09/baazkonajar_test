import { MultiTracker } from '../web/lib/multi-tracker.js';
import type { Track } from '../web/lib/tracking.js';
import { mergeDetections, type RawObjectBox } from '../web/lib/detection.js';

let failures = 0;
function check(name: string, cond: boolean, detail = ''): void {
  if (cond) {
    console.log(`PASS ${name}`);
  } else {
    failures++;
    console.log(`FAIL ${name} ${detail}`);
  }
}

function det(
  x: number,
  conf = 0.8,
  label = 'person',
  kind: Track['kind'] = 'person',
  w = 0.1,
  h = 0.2,
): Track {
  return { id: `d-${x}-${conf}-${w}`, label, kind, x, y: 0.4, w, h, confidence: conf };
}

function raw(
  x: number,
  conf: number,
  label: string,
  w = 0.1,
  h = 0.2,
  y = 0.4,
): RawObjectBox {
  return { label, x, y, w, h, confidence: conf };
}

// T1: confident detection shows on the very first frame.
{
  const t = new MultiTracker();
  const out = t.update([det(0.2, 0.8)]);
  check('T1 instant-confirm', out.length === 1 && out[0].lost === false, JSON.stringify(out));
}

// T2: weak detection needs exactly 2 consecutive hits.
{
  const t = new MultiTracker();
  const first = t.update([det(0.2, 0.4)]);
  const second = t.update([det(0.21, 0.4)]);
  check('T2 weak-2-hit', first.length === 0 && second.length === 1,
    `first=${first.length} second=${second.length}`);
}

// T3: confirmed track survives 3 misses, gone on the 4th (no long ghost).
{
  const t = new MultiTracker();
  t.update([det(0.2, 0.9)]);
  t.update([]);
  t.update([]);
  const third = t.update([]);
  const fourth = t.update([]);
  check('T3 bridge-then-drop', third.length === 1 && third[0].lost && fourth.length === 0,
    `third=${third.length} fourth=${fourth.length}`);
}

// T4: track coasting out of frame drops immediately, not after 3 misses.
{
  const t = new MultiTracker();
  t.update([det(0.9, 0.9)]); // center 0.95
  t.update([det(0.95, 0.9)]); // moving right, smoothed center ~0.99
  const gone = t.update([]); // prediction pushes center past 1.0
  check('T4 out-of-frame-drop', gone.length === 0, JSON.stringify(gone));
}

// T5: matched box snaps mostly to the new detection (tight smoothing).
{
  const t = new MultiTracker();
  t.update([det(0.2, 0.9)]);
  const out = t.update([det(0.24, 0.9)]);
  const moved = out.length === 1 ? (out[0].x - 0.2) / 0.04 : -1;
  check('T5 tight-follow', moved >= 0.6, `moved=${moved.toFixed(2)}`);
}

// T6: stable ID across frames for a moving object.
{
  const t = new MultiTracker();
  const a = t.update([det(0.2, 0.9)]);
  const b = t.update([det(0.24, 0.85)]);
  const c = t.update([det(0.28, 0.85)]);
  check('T6 stable-id', a.length === 1 && b.length === 1 && c.length === 1 &&
    a[0].trackId === b[0].trackId && b[0].trackId === c[0].trackId,
    JSON.stringify([a[0]?.trackId, b[0]?.trackId, c[0]?.trackId]));
}

// T7: vehicle kinds track independently from people.
{
  const t = new MultiTracker();
  const out = t.update([
    det(0.2, 0.9, 'motorcycle', 'vehicle'),
    det(0.6, 0.9, 'person', 'person'),
  ]);
  const kinds = out.map((o) => o.kind).sort().join(',');
  check('T7 vehicle+person', out.length === 2 && kinds === 'person,vehicle', kinds);
}

// T8: wall-clock TTL drops a stale track even with misses to spare.
{
  const t = new MultiTracker();
  t.update([det(0.2, 0.9)]);
  await new Promise((r) => setTimeout(r, 1700));
  const out = t.update([]);
  check('T8 ttl-expiry', out.length === 0, JSON.stringify(out));
}

// T9: tiny shifting boxes (zero IoU) still confirm via center matching.
{
  const t = new MultiTracker();
  const first = t.update([det(0.2, 0.4, 'person', 'person', 0.03, 0.06)]);
  const second = t.update([det(0.23, 0.4, 'person', 'person', 0.03, 0.06)]);
  const third = t.update([det(0.26, 0.4, 'person', 'person', 0.03, 0.06)]);
  check('T9 small-center-match', first.length === 0 && second.length === 1 &&
    third.length === 1 && second[0].trackId === third[0].trackId,
    `f=${first.length} s=${second.length} t=${third.length}`);
}

// T10: same-label NMS keeps the stronger of two overlapping boxes.
{
  const out = mergeDetections([
    raw(0.2, 0.8, 'person'),
    raw(0.21, 0.6, 'person', 0.1, 0.2, 0.41),
  ]);
  check('T10 same-label-nms', out.length === 1 && out[0].confidence === 0.8,
    JSON.stringify(out));
}

// T11: cross-label overlap keeps one box; loose pairs both survive.
{
  const dup = mergeDetections([
    raw(0.3, 0.7, 'person', 0.12, 0.2),
    raw(0.3, 0.6, 'motorcycle', 0.12, 0.2),
  ]);
  const loose = mergeDetections([
    raw(0.1, 0.7, 'person', 0.1, 0.2),
    raw(0.5, 0.6, 'car', 0.15, 0.15),
  ]);
  check('T11 cross-label-dedup', dup.length === 1 && dup[0].label === 'person' &&
    loose.length === 2, `dup=${dup.length} loose=${loose.length}`);
}

// T12: split thresholds + shape veto kill phantoms, keep real objects.
{
  const out = mergeDetections([
    raw(0.1, 0.3, 'person'), // weak person: dropped
    raw(0.3, 0.3, 'car'), // weak vehicle: kept
    raw(0.5, 0.7, 'person', 0.01, 0.2), // pole-thin: dropped
    raw(0.6, 0.7, 'person', 0.4, 0.04), // wire-flat: dropped
    raw(0.7, 0.5, 'person'), // normal: kept
  ]);
  const xs = out.map((o) => o.x).sort().join(',');
  check('T12 thresholds-veto', out.length === 2 && xs === '0.3,0.7', xs);
}

if (failures > 0) {
  console.log(`${failures} FAILURES`);
  process.exit(1);
}
console.log('ALL TRACKER TESTS PASS');
