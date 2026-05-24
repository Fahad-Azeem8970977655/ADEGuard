import os
import json
import random
import pandas as pd

GOLD_NARRATIVES = [
    {"id":"G001","text":"Patient received Pfizer-BioNTech COVID-19 vaccine and developed severe headache and high fever within 6 hours.","age":34,"age_group":"Adult","severity":"Moderate","entities":[{"start":17,"end":44,"label":"DRUG","text":"Pfizer-BioNTech COVID-19 vaccine"},{"start":59,"end":72,"label":"ADE","text":"severe headache"},{"start":77,"end":87,"label":"ADE","text":"high fever"}]},
    {"id":"G002","text":"Elderly 72-year-old male received Moderna mRNA-1273 and experienced anaphylaxis requiring epinephrine.","age":72,"age_group":"Elderly","severity":"Severe","entities":[{"start":34,"end":51,"label":"DRUG","text":"Moderna mRNA-1273"},{"start":68,"end":79,"label":"ADE","text":"anaphylaxis"},{"start":91,"end":102,"label":"DRUG","text":"epinephrine"}]},
    {"id":"G003","text":"Child aged 8 received Influenza vaccine and showed mild injection site redness and low-grade fever.","age":8,"age_group":"Pediatric","severity":"Mild","entities":[{"start":22,"end":39,"label":"DRUG","text":"Influenza vaccine"},{"start":51,"end":78,"label":"ADE","text":"mild injection site redness"},{"start":83,"end":98,"label":"ADE","text":"low-grade fever"}]},
    {"id":"G004","text":"23-year-old female received Johnson and Johnson Janssen COVID-19 vaccine. She developed cerebral venous sinus thrombosis.","age":23,"age_group":"Young Adult","severity":"Severe","entities":[{"start":23,"end":61,"label":"DRUG","text":"Janssen COVID-19 vaccine"},{"start":77,"end":109,"label":"ADE","text":"cerebral venous sinus thrombosis"}]},
    {"id":"G005","text":"Patient took acetaminophen after Pfizer COVID vaccine booster and experienced mild nausea and fatigue.","age":45,"age_group":"Adult","severity":"Mild","entities":[{"start":12,"end":25,"label":"DRUG","text":"acetaminophen"},{"start":32,"end":53,"label":"DRUG","text":"Pfizer COVID vaccine"},{"start":76,"end":87,"label":"ADE","text":"mild nausea"},{"start":92,"end":99,"label":"ADE","text":"fatigue"}]},
    {"id":"G006","text":"Senior patient 68 years old vaccinated with AstraZeneca. Developed moderate myalgia and arthralgia lasting 3 days.","age":68,"age_group":"Elderly","severity":"Moderate","entities":[{"start":44,"end":55,"label":"DRUG","text":"AstraZeneca"},{"start":68,"end":84,"label":"ADE","text":"moderate myalgia"},{"start":89,"end":99,"label":"ADE","text":"arthralgia"}]},
    {"id":"G007","text":"Teenager 16 years old received HPV vaccine Gardasil 9. Experienced syncope immediately post injection.","age":16,"age_group":"Adolescent","severity":"Moderate","entities":[{"start":30,"end":52,"label":"DRUG","text":"HPV vaccine Gardasil 9"},{"start":65,"end":72,"label":"ADE","text":"syncope"}]},
    {"id":"G008","text":"Patient developed severe anaphylactic shock after receiving Moderna COVID-19 booster. Required ICU admission.","age":55,"age_group":"Adult","severity":"Life-Threatening","entities":[{"start":59,"end":81,"label":"DRUG","text":"Moderna COVID-19 booster"},{"start":18,"end":42,"label":"ADE","text":"severe anaphylactic shock"}]},
    {"id":"G009","text":"Infant 6 months old received DTaP vaccine and showed irritability and mild swelling at injection site.","age":0,"age_group":"Infant","severity":"Mild","entities":[{"start":28,"end":40,"label":"DRUG","text":"DTaP vaccine"},{"start":52,"end":64,"label":"ADE","text":"irritability"},{"start":69,"end":98,"label":"ADE","text":"mild swelling at injection site"}]},
    {"id":"G010","text":"Post Pfizer-BioNTech second dose, 28-year-old reported severe chest pain and dyspnea. ECG showed myocarditis.","age":28,"age_group":"Young Adult","severity":"Severe","entities":[{"start":5,"end":21,"label":"DRUG","text":"Pfizer-BioNTech"},{"start":53,"end":70,"label":"ADE","text":"severe chest pain"},{"start":75,"end":82,"label":"ADE","text":"dyspnea"},{"start":95,"end":106,"label":"ADE","text":"myocarditis"}]},
    {"id":"G011","text":"Patient reported moderate hyperglycemia following Novavax COVID-19 vaccine. Blood glucose spike to 320 mg/dL.","age":60,"age_group":"Adult","severity":"Moderate","entities":[{"start":17,"end":39,"label":"ADE","text":"moderate hyperglycemia"},{"start":50,"end":71,"label":"DRUG","text":"Novavax COVID-19 vaccine"}]},
    {"id":"G012","text":"Adolescent 15F received meningococcal vaccine MenACWY. Mild arm pain and soreness resolved within 2 days.","age":15,"age_group":"Adolescent","severity":"Mild","entities":[{"start":23,"end":52,"label":"DRUG","text":"meningococcal vaccine MenACWY"},{"start":54,"end":67,"label":"ADE","text":"Mild arm pain"},{"start":72,"end":80,"label":"ADE","text":"soreness"}]},
]


def generate_synthetic_narratives(n=200, seed=42):
    random.seed(seed)
    drugs = ["Pfizer-BioNTech","Moderna mRNA-1273","AstraZeneca","Novavax","Influenza vaccine","DTaP","Gardasil 9","Janssen vaccine"]
    ades_mild = ["mild fatigue","arm soreness","low-grade fever","mild nausea","redness at injection site"]
    ades_mod  = ["headache","myalgia","fever","vomiting","syncope","rash","arthralgia"]
    ades_sev  = ["anaphylaxis","myocarditis","thrombosis","severe chest pain","seizure"]
    rows = []
    for i in range(n):
        age  = random.randint(0, 85)
        drug = random.choice(drugs)
        sc   = random.choices(["mild","moderate","severe"], weights=[0.5, 0.35, 0.15])[0]
        ade1 = random.choice(ades_mild if sc=="mild" else ades_mod if sc=="moderate" else ades_sev)
        ade2 = random.choice(ades_mild)
        sev  = "Mild" if sc=="mild" else "Moderate" if sc=="moderate" else "Severe"
        if age <= 1:
            ag = "Infant"
        elif age <= 11:
            ag = "Pediatric"
        elif age <= 17:
            ag = "Adolescent"
        elif age <= 34:
            ag = "Young Adult"
        elif age <= 59:
            ag = "Adult"
        else:
            ag = "Elderly"
        rows.append({
            "id": "SYN{:04d}".format(i),
            "text": "Patient received {} and developed {} and {}.".format(drug, ade1, ade2),
            "age": age,
            "age_group": ag,
            "drug": drug,
            "primary_ade": ade1,
            "secondary_ade": ade2,
            "severity": sev,
            "weak_label": sev,
            "source": "synthetic"
        })
    return pd.DataFrame(rows)


def save_gold_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    json_path = os.path.join(script_dir, "gold_annotations.json")
    csv_path  = os.path.join(script_dir, "synthetic_narratives.csv")

    with open(json_path, "w") as f:
        json.dump(GOLD_NARRATIVES, f, indent=2)
    print("Saved {} gold annotations to {}".format(len(GOLD_NARRATIVES), json_path))

    df_syn = generate_synthetic_narratives(200)
    df_syn.to_csv(csv_path, index=False)
    print("Saved {} synthetic narratives to {}".format(len(df_syn), csv_path))

    return GOLD_NARRATIVES, df_syn


if __name__ == "__main__":
    save_gold_data()
