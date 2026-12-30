"""Column definitions for table exports."""

import csv
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "output"
TABLES = {
    "T3": ("localoffers",16,"Cohort|Design|Free ranked|Free min|Free max|Free mean 100|Fixed ranked|Fixed min|Fixed max|Fixed mean 100"),
    "P7": ("jointexchange",16,"Cohort|Design|Ranked J|Ranked mean|Ranked low|Ranked high|Fixed J|Fixed mean|Fixed low|Fixed high"),
    "S5": ("bookingcounts",24,"Set|Cohort|Design|Bookings|Flexible joint|Flexible affected|Fixed joint|Fixed affected"),
    "3": ("example",5,"Turnover|List|Entrants before|Entrants after|Bookings restored|Cases before|Cases after|Gain vs L"),
    "V1": ("minima",16,"Cohort|Design|Min LW minus L cases|Min LW minus W cases|Min W minus LW changes"),
    "V2": ("consistency",12,"Capacity|Set|Settings|Levels|Gain vs L|Gain vs W|Fewer changes than W|Both vs W|All strict|All weak"),
    "U1": ("restorations",16,"Cohort|Design|LW restored|LW entrants displaced|LW original displaced|W restored|W entrants displaced|W original displaced"),
    "T1": ("bandsummary",28,"Capacity|Band end|Full n|Retained n|Reference median|Reference max|Omitted median|Omitted max"),
    "T2": ("bandpairs",16,"Capacity|Fields|Turnover|Earlier band|Later band|Earlier median|Later median|Higher|Same|Lower"),
    "S1": ("policyaudit",16,"Cohort|Design|Free LW minus L cases|Free LW minus W cases|Free LW minus W changes|Equal LW minus W cases"),
    "S2": ("loadpairs",8,"Cohort|Family|10 fields|26 fields|Difference"),
    "S3": ("noannual",8,"Cohort|Design|Free LW minus L cases|Free LW minus W cases|Free LW minus W changes|Equal LW minus W cases"),
    "S4": ("gridaudit",39,"Capacity|Offers|Reference Infeasible|Reference LW above L|Reference LW above W|Reference LW below W|Reference Same leader|Reference Same with shared omission|Omit Infeasible|Omit LW above L|Omit LW above W|Omit LW below W|Omit Same leader|Omit Same with shared omission"),

    "P6": ("protection",4,"Turnover|Cohort|Offers|Same lead|Any missed|Median|Median pct|Range"),
    "2": ("offerlimits",3,"Setting|Places|Target|Maximum offers|Offers at 4.5 pct|Margin at 4.5 pct|Offers at 5 pct|Margin at 5 pct"),
    "R1": ("ukreplay",6,"Period|Rule|Target|Both|Either|Changed add|Changed sub|Gain add|Gain sub|Delta add|Delta sub"),
    "R2": ("upvreplay",16,"Design|Fields|Rule|Both|Either|Changed add|Changed sub|Gain add|Gain sub|Delta add|Delta sub"),
    "Q1": ("protectedoptions",16,"Cohort|Design|Original cases|LW changes|LW gain|LW per 100|W changes|W gain|W per 100"),
    "Q2": ("protectedsummary",4,"Set|N|Fewer LW changes|Higher LW than W|Higher W than L|LW above 0|LW above 5|LW above 10"),
    "P5": ("offerorder",16,"Cohort|Design|Ranked top|Ranked swap 100|Ranked same case mix|Equal top|Equal swap 100|Equal same case mix"),
    "P3": ("ukwithdraw",4,"Term|Rule|Both events/n|Both pct|One events/n|One pct|Gap pp"),
    "P4": ("linkedfirst",16,"Cohort|Design|Ranked joint|Ranked union|Ranked pct|Equal joint|Equal union|Equal pct"),
    "P1": ("outcomereview",16,"Cohort|Design|Both cases/n|Both pct|One cases/n|One pct|Gap pp|U/k pct|Share of cases among affected pct"),
    "P2": ("commitbounds",16,"Cohort|Design|Joint omissions at M|First LW|First W|First both min|First both max|First either min|First either max"),
    "O1": ("termcheck",2,"Term|Modules|Train n|Train events|Test n|Test events|Seats|L AUC|Plus AUC|Sub AUC|L hits|Plus hits|Sub hits"),
    "O2": ("latercheck",6,"Sample|a|b|D|U|Missed pct|B|Equal D|Equal U|Equal missed pct|Equal B"),
    "O4": ("recreated",12,"Cohort|Design|Source|Archive AUC|Rebuilt AUC|Primary AUC|Archive hits|Rebuilt hits|Key ties hits|Primary hits"),
    "O5": ("rankingsensitivity",3,"Scenario|Settings|Both|Joint nonzero|Joint median pct|Changed|Up|Down|Same cases|Reverse at 6 pct|Reverse at 7 pct|Reverse at 8 pct"),
    "O6": ("historicalshares",3,"Scenario|Comparisons|5 pct|10 pct|15 pct|20 pct|25 pct|30 pct|35 pct"),
    "O7": ("registerexample",6,"Scenario|Booked pct|Holders|Priority|Alternative|Target|Priority shift|Alternative shift|Reversal"),
    "O3": ("histcheck",4,"Order|Drop|Max current AUC gap|Current hits gap min|Current hits gap max|Earlier AUC MAE|Earlier hits MAE|Missed min pct|Missed max pct"),
    "N1": ("portreview",6,"Sample|Set|LW changed|W changed|Jointly omitted|Cases omitted jointly|At risk|Missed pct|Combined"),
    "N2": ("oldcounts",4,"Cohort|Set|L old|L current|LW old|LW current|W old|W current"),
    "M3": ("reviewtasks",16,"Cohort|Design|Original min|Original max|Original observed|Missed|Missed pct|Outsiders|Combined min|Combined max|Combined observed"),
    "M2": ("workload", 16, "Cohort|Design|k|LW replacements|W replacements|Unique each|Joint min|Joint max|Joint observed|Combined review"),
    "A2": ("timing", 10, "Field group|Period or provenance|Use|Monthly analysis"),
    "C2": ("limits", 16, "Cohort|Design|M|As ranked entrants [95%]|At M entrants [95%]|At M total [95%]|Jointly omitted ranked (students/cases)|Jointly omitted at M (students/cases)|Change in W total beyond M"),
    "C3": ("shuffled", 4, "Cohort|Design|Reference ranked|Reference at M|Ranked entrants W/tie/LW|Range ranked|Equal entrants W/tie/LW|Range equal|Equal total W/tie/LW|Range total"),
    "C4": ("budgets", 9, "Rule|Unequal counts|Entrants W/tie/LW|Entrant range|Total W/tie/LW|Total range"),
    "I3": ("commitments", 16, "Cohort|Design|M|LW lost ranked|LW lost at M|LW restored cases|LW displaced cases|LW change|W lost ranked|W lost at M|W restored cases|W displaced cases|W change"),
    "J3": ("portability", 6, "Test|Design|LW changes|W changes|M|Entrants ranked|Entrants at M|Total ranked|Total at M|Jointly omitted at M (students/cases)"),
    "J4": ("targets", 3, "Main proxy|A|B|Total"),
    "K3": ("monthly", 16, "Cohort|Folds|Reg.|Rule|LW changes|W changes|Entrants|Entrant tie range|Total|Total tie range|Jointly omitted (students/cases)"),
    "1": (
        "entrants",
        16,
        "Cohort|Design|L cases|LW cases/new|LW %|LW net|W cases/new|W %|W net|Unique to each",
    ),
    "A1": ("risk", 5, "Definition|Students|Cases|Difference in risk differences (pp, 95% CI)"),
    "B1": ("cal", 12, "Sample|Group|Inputs|Students|Cases|O/E|Slope|Brier score"),
    "C1": ("stability", 4, "Population|Design|Between L lists (%)|LW vs L (%)|Net cases"),
    "E1": ("sim", 12, "Cohort|Design|Ranks|Cases|Difference (pp)|Simultaneous interval (pp)"),
    "F1": (
        "decisions",
        6,
        "Cohort|Design|LW entrants|LW net|LW-L recall CI (pp)|W entrants|W net|W-L recall CI (pp)",
    ),
    "G1": (
        "grid",
        16,
        "Population|Design|W-L AUC [95% CI]|W-L recall (pp) [95% CI]|W-L net cases|LW-L net cases",
    ),
    "G2": ("decision", 12, "Population|Design|Source|AUC|AP|Cases|PT cases|PT false positives"),
    "G3": ("privacy", 9, "Inputs|Pooled AUC|AP|TPR (%)|Within-load AUC (95% CI)|Equal cells"),
    "H1": ("exchange", 16, "Cohort|Design|Addition|Substitution|Difference|Tie lower bound"),
    "I1": (
        "direct_intervals",
        16,
        "Cohort|Design|Turnover gap|Unique share|Recall gap|Exchange gap",
    ),
    "I2": (
        "staged",
        16,
        "Cohort|Design|First L|Second L|Second W|Second LW|W-L once|W-L staged|W-L change|LW-L once|LW-L staged|LW-L change",
    ),
    "J1": ("transfer_metrics", 6, "Test|Fields|L AUC|L hits|W AUC|W hits|LW AUC|LW hits"),
    "J2": (
        "transfer_pairs",
        6,
        "Test|Fields|LW vs W (LW only)|LW vs W (W only)|LW vs L (LW only)|LW vs L (L only)|W vs L (W only)|W vs L (L only)",
    ),
    "K1": ("sensitivity", 12, "Design|Inputs|Rule|L|W|LW|LW-L|LW only|W only|Net|Sum"),
    "K2": (
        "coverage_change",
        4,
        "Design|Source|Original AUC|Reduced AUC|Entrants|Share of places|Change in cases",
    ),
    "L1": ("disagreement", 16, "Cohort|Design|x|y|h|Min D|Max D|Values|Observed D"),
    "M1": (
        "continuity",
        16,
        "Cohort|Design|Selected by L|Selected by all three|L missed by LW|L missed by W|L missed by both (min)|L missed by both (max)|L missed by both (observed)|L missed by both (% of L cases)",
    ),
}


def plain(text):
    return (
        text.strip().replace("$", "").replace(r"\%", "%").replace(r"\,", " ").replace("--", "–")
    )


def export():
    folder = OUTPUT / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for number, (stem, count, headings) in TABLES.items():
        columns = headings.split("|")
        lines = (OUTPUT / "rows" / (stem + ".tex")).read_text(encoding="utf-8").splitlines()
        rows = []
        for line in lines:
            if not line.strip() or line.strip() == r"\midrule":
                continue
            row = [plain(v) for v in line.strip().removesuffix(r"\\").split("&")]
            if not row[0] and number in ("J1", "J2", "K2"):
                row[0] = rows[-1][0]
            if len(row) != len(columns) or not all(row) or any("\\" in field for field in row):
                raise ValueError(f"Invalid row in Table {number}: {line}")
            rows.append(row)
        if len(rows) != count:
            raise ValueError(f"Unexpected number of rows in Table {number}")
        with (folder / f"Table_{number}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)
    print(f"Exported {len(TABLES)} numbered tables.")


if __name__ == "__main__":
    export()
