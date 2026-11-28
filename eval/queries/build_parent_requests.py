"""Builds eval/queries/parent_requests.jsonl - the evaluation requests and their gold preference forms.

Status: DRAFT. These requests were drafted with AI assistance and must be read and corrected by the author
before results are reported as "hand-written and checked" (Milestone 1 report, section 2). After review,
change STATUS to "reviewed" and re-run this script.
Gold-form conventions: ages in years (months/12, rounded to 2 dp); budgets in LKR; interests are short
lowercase topics; product_type and avoid use configs/taxonomy.yaml; anything not stated is null / [].
"""
import json
from pathlib import Path

STATUS = "draft"

# (text, age, budget_lkr, interests, product_type, avoid, difficulty)
R = [
    ("My son is 5 and loves cars. Something he can learn from, under Rs 5,000. Nothing with small parts please.", 5, 5000, ["cars", "learning"], "vehicles", ["small_parts"], "medium"),
    ("Birthday gift for a 7 year old girl who likes art and drawing, budget Rs 4000", 7, 4000, ["art", "drawing"], "arts_crafts", [], "easy"),
    ("Looking for a puzzle for my 4 year old", 4, None, ["puzzles"], "puzzles", [], "easy"),
    ("18 month old baby, something for sensory play, no batteries, under 3k", 1.5, 3000, ["sensory play"], "baby_toddler", ["batteries"], "medium"),
    ("my duwa is 6, she is crazy about unicorns. max Rs 6000", 6, 6000, ["unicorns"], None, [], "medium"),
    ("Need a STEM kit for a 10 year old boy interested in robots and coding. Can spend up to LKR 15,000", 10, 15000, ["robots", "coding"], "stem", [], "easy"),
    ("lego type building toy for 8yo, around 10000 rupees", 8, 10000, ["building"], "building", [], "easy"),
    ("A soft toy for a newborn, nothing with small parts", 0.25, None, ["soft toy"], "plush", ["small_parts"], "medium"),
    ("Board game the whole family can play, kids are 6 and 9, budget 7000", 6, 7000, ["family games"], "games", [], "hard"),
    ("My nephew turns 3 next week. He loves trucks and diggers. Below Rs 3500", 3, 3500, ["trucks", "construction"], "vehicles", [], "medium"),
    ("pretend kitchen set for a 4 year old girl", 4, None, ["cooking"], "pretend_play", [], "easy"),
    ("Something to keep a 5 year old busy on a long flight, no screens and not noisy", 5, None, ["travel activity"], None, ["noise", "screens"], "hard"),
    ("Remote control car for a 9 year old, up to Rs 8,000", 9, 8000, ["cars", "remote control"], "vehicles", [], "easy"),
    ("dinosaur toys for my 4yo son, he is obsessed with dinos", 4, None, ["dinosaurs"], "figures", [], "easy"),
    ("Gift for a 2 year old toddler, educational, rs 2500 max", 2, 2500, ["learning"], "baby_toddler", [], "medium"),
    ("science experiment kit for 11 year old girl, she wants to be a chemist", 11, None, ["science", "chemistry"], "stem", [], "easy"),
    ("Doll for my 5 year old daughter under 4000 rupees", 5, 4000, ["dolls"], "dolls", [], "easy"),
    ("My putha is 7 and loves space and planets. Rs 5000", 7, 5000, ["space"], None, [], "medium"),
    ("Outdoor toy for a 6 year old to play in the garden", 6, None, ["outdoor play"], "outdoor", [], "easy"),
    ("Musical toy for a 1 year old but not too loud please", 1, None, ["music"], "baby_toddler", ["noise"], "medium"),
    ("train set for 3 year old, wooden if possible, budget 6k", 3, 6000, ["trains"], "vehicles", [], "medium"),
    ("craft kit for 9 year old who loves making bracelets, no glitter", 9, None, ["jewellery making", "crafts"], "arts_crafts", ["mess"], "medium"),
    ("toy for 8 month old to help with crawling", 0.67, None, ["crawling"], "baby_toddler", [], "medium"),
    ("magnetic tiles for my 5 year old twins, budget is 12000", 5, 12000, ["building", "magnetic tiles"], "building", [], "easy"),
    ("something for a 12 year old boy who likes football", 12, None, ["football"], "outdoor", [], "medium"),
    ("Card game for 8 year old, cheap, under Rs 1500", 8, 1500, ["card games"], "games", [], "easy"),
    ("doctor kit pretend play for 3 year old", 3, None, ["doctor"], "pretend_play", [], "easy"),
    ("A gift for my granddaughter, she is 6, likes horses", 6, None, ["horses"], None, [], "medium"),
    ("stacking toy for a baby, 9 months, no batteries", 0.75, None, ["stacking"], "baby_toddler", ["batteries"], "medium"),
    ("my son is almost 4 and he loves superheroes, around Rs 3000", 4, 3000, ["superheroes"], "figures", [], "medium"),
    ("jigsaw puzzle 100 pieces for 7 year old", 7, None, ["puzzles"], "puzzles", [], "easy"),
    ("coding robot for a 6 year old beginner, no app needed, budget Rs 20,000", 6, 20000, ["coding", "robots"], "stem", ["screens"], "hard"),
    ("a plush unicorn for a 3 year old girl", 3, None, ["unicorns"], "plush", [], "easy"),
    ("Walkie talkies for two brothers aged 8 and 10", 8, None, ["walkie talkies"], "electronics", [], "hard"),
    ("What can I buy a 5 year old who has everything? Max 5000 rupees", 5, 5000, [], None, [], "hard"),
    ("bath toys for a 1 year old", 1, None, ["bath toys"], "baby_toddler", [], "easy"),
    ("ride on toy for 2 year old", 2, None, ["ride-on"], "vehicles", [], "easy"),
    ("I want something educational for maths for my 6 year old, numbers and counting, LKR 3000", 6, 3000, ["math", "numbers"], "stem", [], "medium"),
    ("toy farm animals set for a 3 yr old", 3, None, ["farm", "animals"], "figures", [], "easy"),
    ("a scooter for a 7 year old girl, under 10k", 7, 10000, ["scooter"], "outdoor", [], "medium"),
    ("Spy or detective kit for a 9 year old who loves mysteries", 9, None, ["spy", "mysteries"], "pretend_play", [], "hard"),
    ("Something quiet for my 4 year old to do alone, he likes building", 4, None, ["building"], "building", ["noise"], "medium"),
    ("Toy for a 10 month old that is safe to chew", 0.83, None, ["teething"], "baby_toddler", ["small_parts"], "hard"),
    ("magic tricks set for 8 year old boy, rs 2500", 8, 2500, ["magic"], None, [], "medium"),
    ("dollhouse with furniture for 5 year old, budget up to 15000 rupees", 5, 15000, ["dollhouse"], "dolls", [], "easy"),
    ("my 6 yo daughter wants a microscope", 6, None, ["science", "microscope"], "stem", [], "easy"),
    ("Need toys for a 3 year old with autism, likes spinning things and lights", 3, None, ["sensory play", "lights"], None, [], "hard"),
    ("Kinetic sand or play dough for a 4 year old, my wife says no mess though!", 4, None, ["sensory play"], "arts_crafts", ["mess"], "hard"),
    ("present for 11 year old who likes cricket, below Rs 5000", 11, 5000, ["cricket"], "outdoor", [], "medium"),
    ("aeroplane toy for 2 yr old boy", 2, None, ["planes"], "vehicles", [], "easy"),
    ("Building blocks for a toddler", 2, None, ["building"], "building", [], "medium"),
    ("toy cash register for pretend shop, child is 4", 4, None, ["shopping"], "pretend_play", [], "medium"),
    ("an ocean themed toy for 5 year old who loves sharks", 5, None, ["ocean", "sharks"], None, [], "medium"),
    ("Water guns for kids 7 and up, for a pool party", 7, None, ["water play"], "outdoor", [], "medium"),
    ("drawing tablet that is not electronic, for a 6 year old, no batteries", 6, None, ["drawing"], "arts_crafts", ["batteries", "screens"], "hard"),
    ("bug catching kit for a 5 yo who loves insects", 5, None, ["bugs", "nature"], "outdoor", [], "medium"),
    ("Racing track with cars for my 6 year old son, under Rs 7,500", 6, 7500, ["cars", "racing"], "vehicles", [], "easy"),
    ("A fun game to learn letters and reading for a 4 year old", 4, None, ["letters", "reading"], "stem", [], "medium"),
    ("princess dress up costume for 3 year old", 3, None, ["princess", "dress up"], "pretend_play", [], "easy"),
    ("my kid is 9 and is into Minecraft, any toys like that? budget 4000", 9, 4000, ["minecraft", "building"], None, [], "hard"),
    ("Volcano science kit, son is 8", 8, None, ["science", "volcano"], "stem", [], "easy"),
    ("cheap toys for a party bag, kids around 6", 6, None, ["party favours"], None, [], "hard"),
    ("Toy for 12 month old learning to walk", 1, None, ["walking"], "baby_toddler", [], "medium"),
    ("Strategy board game for a smart 12 year old, Rs 6000", 12, 6000, ["strategy games"], "games", [], "medium"),
    ("Hand puppets for storytelling for a 4 year old", 4, None, ["puppets", "storytelling"], "pretend_play", [], "easy"),
    ("Toy tool set for 3 year old who copies his dad fixing things", 3, None, ["tools"], "pretend_play", [], "medium"),
    ("Rs 2000 budget, 5 year old, any small gift for a classmate's birthday", 5, 2000, [], None, [], "hard"),
    ("painting set for 8 year old girl, she loves colours", 8, None, ["painting"], "arts_crafts", [], "easy"),
    ("A balance bike for a 3 year old, max LKR 18,000", 3, 18000, ["bike"], "outdoor", [], "easy"),
    ("Toy camera for a 6 year old that takes real pictures", 6, None, ["camera", "photography"], "electronics", [], "medium"),
    ("my 2 year old puts everything in his mouth, need a safe toy with animals", 2, None, ["animals"], "baby_toddler", ["small_parts"], "hard"),
    ("solar system model kit for 10 year old", 10, None, ["space"], "stem", [], "easy"),
    ("Action figures for a 7 year old boy, under Rs 3000", 7, 3000, ["action figures"], "figures", [], "easy"),
    ("shape sorter for 15 month old", 1.25, None, ["shapes"], "baby_toddler", [], "easy"),
    ("A fun gift for a 10 year old girl who likes slime but mom hates mess, Rs 3500", 10, 3500, ["slime"], None, ["mess"], "hard"),
    ("marble run for a 6 year old", 6, None, ["marble run", "building"], "building", [], "easy"),
    ("Toys that help a 3 year old learn colours and shapes, below 2500", 3, 2500, ["colours", "shapes"], "baby_toddler", [], "medium"),
    ("Something for a 9 year old who loves animals and nature, not a screen", 9, None, ["animals", "nature"], None, ["screens"], "hard"),
    ("Monster truck toy for 5yo, budget 4000 LKR", 5, 4000, ["trucks"], "vehicles", [], "easy"),
    ("Educational toy for a 4 year old, she's very curious, about 5000 rupees, no small parts and no batteries", 4, 5000, ["learning"], None, ["batteries", "small_parts"], "hard"),
    # q081-q090: added after the 2026-11-28 review to cover gaps the critic found (no age, over 12, '/-' and range
    # budgets, typos, Sinhala-English code-mixing, siblings of different ages)
    ("Looking for a birthday present for a boy who loves dinosaurs, budget Rs 3000", None, 3000, ["dinosaurs"], None, [], "medium"),
    ("Any good board games for the whole family? Nothing too expensive", None, None, ["board games", "family games"], "games", [], "medium"),
    ("gift for my 13 year old nephew, he likes science experiments, upto 6000/-", 13, 6000, ["science experiments"], "stem", [], "medium"),
    ("puthata avurudu 5i, cars walata godak asai. Rs 4000 withara budget ekak", 5, 4000, ["cars"], None, [], "hard"),
    ("duwata avurudu 3i, soft toy ekak oni, podi kalla thiyena ewa epa", 3, None, ["soft toy"], "plush", ["small_parts"], "hard"),
    ("hi, nead a gift for 6yr old gurl who luvs drawin and colorin, max 2500", 6, 2500, ["drawing", "colouring"], None, [], "hard"),
    ("lego for 8 yr old, between 5000 and 8000 rupees", 8, 8000, ["lego"], "building", [], "medium"),
    ("My twins turn 2 next month and my older one is 7. Something they can all play with together, no small parts", 2, None, ["playing together"], None, ["small_parts"], "hard"),
    ("Rs 1500 ta adu, 4 year old kenekta gift ekak", 4, 1500, [], None, [], "hard"),
    ("Does your shop have a doctor set? For my daughter, she's turning 5. Don't want anything with batteries", 5, None, ["doctor"], "pretend_play", ["batteries"], "medium"),
]


def main():
    out = Path(__file__).with_name("parent_requests.jsonl")
    with open(out, "w") as f:
        for i, (text, age, budget, interests, ptype, avoid, diff) in enumerate(R, 1):
            gold = {"child_age_years": None if age is None else round(float(age), 2),
                    "budget_max_lkr": None if budget is None else float(budget),
                    "interests": interests, "product_type": ptype, "avoid": sorted(avoid)}
            f.write(json.dumps({"id": f"q{i:03d}", "text": text, "gold": gold, "difficulty": diff,
                                "status": STATUS}) + "\n")
    print(f"wrote {len(R)} requests -> {out}")


if __name__ == "__main__":
    main()
