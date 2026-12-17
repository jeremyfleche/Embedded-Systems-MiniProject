# Gesture recording protocol

One recording day, 4 people (A, B, C, D), one PYNQ-Z2 + LSM6DSO32 setup.
Goal: a dataset that meets the MiniProject requirements — ≥ 4 gestures + idle,
several sessions, several users, train/val/test split by recording, raw data kept.

| What | Value |
|---|---|
| Classes | `circle`, `square`, `triangle`, `stroke`, `idle` |
| One take | one 4 s window = 416 frames at 104 Hz: 1 s still, then the gesture (~2 s), then still |
| Per block | 10 takes × 5 classes = 50 takes (~7 min) |
| Per person | 4 blocks = 200 takes + 1 freestyle block (20 takes) |
| Total | 800 main takes (160 per class) + 80 freestyle |
| Exact order | [`recording_sheets.md`](recording_sheets.md) / [`recording_order.csv`](recording_order.csv) |

---

## 1. How every gesture is made

### Rules that apply to every shape

1. **Grip.** Hold the IMU the same way for every take: the tape arrow on the board points **up**,
   the marked face points **toward you**. Mark the board with tape before the day starts.
2. **Plane.** Draw in a **vertical plane in front of your chest**, as if drawing on a window
   about 40 cm in front of you. Elbow bent, not a fully stretched arm.
3. **Move the arm, not the wrist.** Keep the wrist stiff, so the board keeps facing you the whole
   time. Don't twist or tilt the board while drawing.
4. **Size.** About **30 cm** across (roughly an A4 page width plus a bit). The stroke is about 40 cm.
5. **Speed.** One smooth movement at a natural pace, **about 2 s, never more than 2.5 s**. No pauses
   in the middle, no slow tracing. (The old recordings took 2.0 s on median.)
6. **Always clockwise**, always from the start point given below.
7. **Stop dead at the end** and hold still until the operator says "done".

### The four shapes

As seen by the person drawing (S = start, arrows = direction):

```
  CIRCLE                SQUARE                TRIANGLE              STROKE

      S                 S ──────►┐                S
   ╭──►──╮              ▲        │               ╱ ╲
  │       │             │        ▼              ↗   ↘
  ▲       ▼             │        │             ╱     ╲
  │       │             └◄───────┘            └───◄───┘         S ───────────►
   ╰──◄──╯
```

| Shape | Start | Path | Notes |
|---|---|---|---|
| **circle** | top | clockwise, one full turn back to the top | round, not an oval; exactly one turn, no overlap |
| **square** | top-left corner | right → down → left → up, back to top-left | clear corners, but don't stop at them |
| **triangle** | top point | down-right → straight left along the bottom → up back to the top | roughly equal sides, flat bottom edge |
| **stroke** | left | one straight horizontal line to the right, at chest height | don't come back; stop at the right end |

### Idle (no gesture)

Idle must look like "real life when nobody is drawing", not only "board on the table". Every block
has 2 takes of each variant. The sheet says which variant to do:

| Variant on sheet | What to do during the 4 s |
|---|---|
| **table** | board lies on the table, nobody touches it |
| **hold still** | hold the board in the drawing position, as still as you can |
| **pick up put down** | board starts on the table; pick it up to drawing position (or put it down) |
| **wobble** | hold it in the drawing position and make small, random, aimless hand movements (< 10 cm) |
| **abandoned start** | start one of the shapes, stop after about a quarter of it, then hold still |

"Abandoned start" is deliberately hard: it teaches the model that a fragment is not a gesture.

---

## 2. One take, step by step

Two roles at the laptop: the **performer** (holds the IMU) and the **operator** (runs
`capture_data.py`, reads the sheet, presses capture). The next person in line can be the operator.

1. Operator reads the next line of the sheet aloud: *"Take 17, circle."*
2. Performer gets into the start position and holds the board still.
3. Operator presses **capture** and says **"still"**. Count one second in your head.
4. Operator says **"draw"**. Performer draws the shape (~2 s) and stops dead.
5. Performer holds still until the operator says **"done"** (window ends 4 s after capture was pressed).
6. Wait for the transfer (~2 s) and check the take (section 4). Then tick it off on the sheet.

The window is 4 s: 1 s still, about 2 s of gesture, and about 1 s of stillness after it. The still
part after the gesture matters: training uses windows that contain only the end of a gesture as
"not a gesture yet / any more" examples. If someone starts before "draw" or draws so slowly that the shape gets cut off,
the script warns about it: redo the take.

---

## 3. Recording order

### Blocks rotate between people

Nobody records all their takes in one sitting. Each person does **4 blocks**, and the blocks rotate:

| Round | Slot order | Block |
|---|---|---|
| 1 | A → B → C → D | b1 |
| 2 | B → C → D → A | b2 |
| 3 | C → D → A → B | b3 |
| 4 | D → A → B → C | b4 |
| Freestyle | A → B → C → D | free |

Why:
- Between two of your own blocks you put the board down and wait for 3 others. You come back with a
  fresh grip and a slightly different posture, which makes the blocks behave like separate sessions.
- Changes during the day (sensor warm-up, tiredness, room temperature) are spread over every person and
  every class, so they can't line up with one of them.
- A different person starts each round, so nobody is always first or always last.

### Inside a block

Follow [`recording_sheets.md`](recording_sheets.md) **exactly**: print it, or keep it open next to the
console. The order is generated by `py_code/make_recording_order.py` (fixed seed) and has these
properties:

- 10 mini-rounds of 5 takes; **every mini-round contains each class once**, so a block that is cut
  short is still balanced;
- the same class never appears twice in a row;
- every block has its own random order, so the sequence can't be memorized.

**Bad take:** press `x` (deletes it), redo the **same** label straight away, then continue down the sheet.

### Freestyle block (last)

After round 4, each person records 5 takes of each shape (20 takes, no idle) **their own way**: any
start point, any direction, any size. These go to separate `<user>_free/` folders and are **never** used
for training, validation or the main test. They're only for the report question "how does the model
handle gestures that break the rules?".

---

## 4. Checking each take

Re-record (press `x`, redo the same label) if:

- `dropped` is not 0;
- any channel is near full scale (|value| > 31 000): saturated;
- the shape was cut off by the end of the window, or started before "draw";
- the board was moving during the still first second;
- the performer did the wrong shape, direction or start point.

Every ~10 takes, or whenever something feels off, plot the last take:
`python plot_imu.py file <path>`.

---

## 5. Splits (fixed before any training)

| Block | Split |
|---|---|
| b1, b2 | train |
| b3 | validation |
| b4 | test |
| free | freestyle (separate evaluation only) |

- The split is decided **per recording, before windowing**, as the assignment requires. All 6 configs
  ({CNN, SNN} × {raw, FIR, IIR}) use exactly this split.
- Normalization statistics come from the train split only.
- **Extra experiment: leave one person out.** Train on 3 people and test on the 4th, 4 times. This
  shows how the model does on people it has never seen. Doing it for one config is enough.
- The old 13-per-class recordings (`py_code/dataset/`, Nov 2026, no idle or stroke) become session
  `s0`, train only, or are left out.

Filtered datasets (`dataset_fir`, `dataset_iir`) are **generated offline** from the raw recordings with
the bit-exact filter models. Run each filter over the whole 416-frame recording, including the still
lead-in, so its start-up transient has mostly died out before the gesture begins (the 19-tap FIR
needs 18 samples; check the IIR's settling time against the 104-sample lead-in). Raw files are never edited.

---

## 6. Files and metadata

```
py_code/recordings/raw/
    A_b1/001_idle.csv  002_stroke.csv ...  (<take>_<label>.csv, take = number on the sheet)
    A_b2/ ... D_b4/
    A_free/ ... D_free/            freestyle blocks
py_code/recordings/manifest.csv    rebuilt from the files after every save/delete/note
```

CSV header line of each take:

```
# label=circle user=A block=b1 take=17 split=train idle_variant= hand=R preroll=104 sample_rate_hz=104 dropped=0 captured=2026-12-..T..:..:.. note=
```

`manifest.csv` columns: `file, user, block, take, label, idle_variant, split, hand, dropped, captured, note`.

- Use **only the code letters A–D** in files and the report. Keep the name ↔ letter list on paper,
  off the repo.
- Write down each person's handedness. Left-handed people still draw clockwise from the same start.
- Use the `note` column for anything odd ("sneezed", "cable caught"). Mark takes there instead of
  deleting them after the day.

---

## 7. The day

| Time | What |
|---|---|
| 0:00–0:30 | **Setup.** Program the bitstream, open the console, do 2 test takes and plot them (`dropped=0`, sensible values). Tape-mark the board. |
| 0:30–0:45 | **Briefing.** Show all 4 shapes and the idle variants to everyone (section 1). Each person does 2–3 practice takes of every shape (not saved). |
| 0:45–1:20 | **Round 1** (slots 1–4) |
| 1:20–1:30 | Break. **Copy the data to a second place** (USB stick or cloud). |
| 1:30–2:05 | **Round 2** (slots 5–8) |
| 2:05–2:40 | **Round 3** (slots 9–12) |
| 2:40–2:50 | Break + backup |
| 2:50–3:25 | **Round 4** (slots 13–16) |
| 3:25–3:45 | **Freestyle** (slots 17–20) |
| 3:45–4:00 | Final backup; count files per user/block/class against `recording_order.csv`. |

About 4 hours including breaks. If time runs short, drop freestyle first, never a main block.

---

## 8. To prepare before the day

- [x] `capture_data.py` follows the sheet: `python capture_data.py --user A --block b1 --hand R`.
      Shows the next label, checks each take, keeps `manifest.csv` up to date. `x` = redo the last take,
      `n` = add a note, `q` = quit. A restart resumes at the first missing take.
- [ ] Print `recording_sheets.md` (20 slots).
- [ ] Test the full flow once with one person for one block.
- [ ] Tape marks on the board: arrow up, front face.
