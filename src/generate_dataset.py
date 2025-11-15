# src/generate_dataset.py
import csv, os

OUT = "../data/sample_comments.csv"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

categories = {
    "Praise": ["Amazing work! Loved the animation.", "Really beautiful visuals, great job!", "This is awesome, I'm impressed."],
    "Support": ["Keep going, you're doing great!", "I support this idea, continue the good work.", "Don't stop — love the effort."],
    "Constructive_Criticism": ["The animation was okay but the voiceover felt off.", "Good attempt — pacing is slow.", "Nice colors but text is hard to read on mobile."],
    "Hate": ["This is trash, quit now.", "Worst thing I've seen, you're awful.", "Garbage content and terrible taste."],
    "Threat": ["I'll report you if this continues.", "Keep this up and you'll regret it.", "This is unacceptable, watch your back."],
    "Emotional": ["This reminded me of my childhood.", "I cried watching this, so nostalgic.", "This hits me right in the heart."],
    "Spam": ["Follow me for followers", "Check out my profile for free gifts!", "Buy cheap watches at example.com"],
    "Question_Suggestion": ["Can you make one on topic X?", "Could you add captions next time?", "Any chance of a behind-the-scenes video?"]
}

rows = []
id_ = 1
# generate 20 examples per class -> 160 rows
for label, seeds in categories.items():
    for i in range(20):
        seed = seeds[i % len(seeds)]
        comment = seed if i == 0 else f"{seed} #{i+1}"
        rows.append((id_, comment, label))
        id_ += 1

with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "comment", "label"])
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT}")
