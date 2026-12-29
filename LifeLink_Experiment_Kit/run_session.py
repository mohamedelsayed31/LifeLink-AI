"""LifeLink experiment - session logger (run by the facilitator, one participant at a time).

Usage (cmd, inside the kit folder):   python run_session.py
The participant uses the LifeLink app; the facilitator presses Enter here to start/stop
each trial. Every trial is saved immediately to data/experiment_data.csv, so nothing is
lost if the program is closed.
"""
import csv, os, random, sys, time
from datetime import datetime
import config

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "experiment_data.csv")
RATE = os.path.join(HERE, "data", "ratings.csv")
FIELDS = ["user_id", "condition", "order_position", "task", "trial_index",
          "time_s", "success", "error_count", "notes", "timestamp"]
RFIELDS = ["user_id", "condition"] + [k for k, _ in config.RATINGS] + ["timestamp"]


def append(path, fields, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def ask(prompt, valid=None):
    while True:
        a = input(prompt).strip()
        if valid is None or a.lower() in valid:
            return a
        print("   please type one of:", "/".join(valid))


def ask_int(prompt, lo, hi):
    while True:
        a = input(prompt).strip()
        if a.isdigit() and lo <= int(a) <= hi:
            return int(a)
        print(f"   please type a number {lo}-{hi}")


def condition_order(user_num):
    """Counterbalance: rotate the condition list by participant number."""
    c = config.CONDITIONS
    k = (user_num - 1) % len(c)
    return c[k:] + c[:k]


def main():
    print("=" * 60)
    print(" LifeLink AAC - experiment session")
    print("=" * 60)
    n = ask_int("Participant number (1-5, or more): ", 1, 99)
    uid = f"P{n:02d}"
    order = condition_order(n)
    print(f"\n{uid}: condition order = {' -> '.join(order)}")
    print("Read the instructions in docs/Protocol.md to the participant now.")
    print("Make sure the consent form is signed.\n")
    input("Press Enter to begin... ")

    for pos, cond in enumerate(order, 1):
        print("\n" + "-" * 60)
        print(f" CONDITION {pos}/{len(order)}: {config.CONDITION_LABELS.get(cond, cond)}")
        print("-" * 60)
        input("Give the participant ~1 minute practice, then press Enter to start trials... ")
        trials = [t for t in config.TASKS for _ in range(config.REPETITIONS)]
        random.Random(f"{uid}-{cond}").shuffle(trials)   # same random order if re-run
        for i, task in enumerate(trials, 1):
            print(f"\n Trial {i}/{len(trials)}  ->  say to participant: \"Send '{task}'\"")
            input("   Press Enter the moment you finish saying it (timer starts)... ")
            t0 = time.perf_counter()
            input("   Press Enter when the request APPEARS on the nurse screen, or when they give up / 60 s pass... ")
            dt = round(time.perf_counter() - t0, 2)
            ok = ask(f"   [{dt} s] Correct request arrived? (y/n): ", {"y", "n"}).lower() == "y"
            err = ask_int("   Number of errors (wrong selections / Back needed / false triggers): ", 0, 50)
            note = input("   Note (optional, Enter to skip): ").strip()
            append(DATA, FIELDS, dict(user_id=uid, condition=cond, order_position=pos, task=task,
                                      trial_index=i, time_s=dt, success=int(ok), error_count=err,
                                      notes=note, timestamp=datetime.now().isoformat(timespec="seconds")))
            print("   saved.")
        print(f"\n Ratings for {cond} (1 = strongly disagree ... 5 = strongly agree):")
        r = {"user_id": uid, "condition": cond, "timestamp": datetime.now().isoformat(timespec="seconds")}
        for key, q in config.RATINGS:
            r[key] = ask_int(f"   {q} ", 1, 5)
        append(RATE, RFIELDS, r)

    print("\nSession complete. Thank the participant.")
    print("Data saved in data/experiment_data.csv and data/ratings.csv")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Trials already finished are saved.")
        sys.exit(0)
