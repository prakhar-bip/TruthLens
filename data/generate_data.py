"""
Deterministic synthetic corpus generator for TruthLens Core ML pipelines.

Generates deduplicated, multi-domain corpora for:
1. Credibility Classification (0 = REAL, 1 = FAKE)
2. Political Bias Classification (0 = LEFT, 1 = CENTER, 2 = RIGHT)

Deliberately avoids fixed boilerplate suffixes and includes cross-topic
overlap and varied tones (e.g., negative-topic real journalism and calm-toned
misinformation) so scikit-learn classifiers learn genuine lexical, n-gram,
and stylometric patterns instead of memorizing single template strings.
"""

import csv
import os
import random

SEED = 42


def _build_news_dataset(rng: random.Random, target_per_class: int = 600) -> list[dict]:
    real_leads = [
        "Federal regulators published updated guidance on grid reliability following a six-month technical review.",
        "Quarterly labor statistics released Friday show steady hiring across healthcare, logistics, and manufacturing.",
        "Researchers at three public universities documented measurable improvements in battery energy density during peer-reviewed trials.",
        "Municipal transit officials approved a phased modernization budget for commuter rail signaling systems.",
        "Central bank minutes released Wednesday indicate policymakers will monitor core inflation before adjusting rates.",
        "The regional public health department reported a 14 percent decline in winter respiratory hospitalizations compared with last year.",
        "Trade delegates concluded talks in Geneva with an agreement on customs data interoperability standards.",
        "A longitudinal clinical study involving 2,400 participants linked regular aerobic activity to improved vascular markers.",
        "Meteorological agencies upgraded coastal flood sensors ahead of the autumn storm season.",
        "Semiconductor manufacturers reported modest inventory normalization in fourth-quarter earnings disclosures.",
        "Auditors from the state comptroller's office identified accounting delays in two infrastructure grant programs.",
        "Oceanographic surveys recorded shifting thermal currents along the eastern continental shelf.",
        "The Department of Agriculture revised annual grain harvest forecasts downward due to prolonged regional drought.",
        "Cybersecurity analysts issued a patch advisory addressing an authentication vulnerability in enterprise routers.",
        "City planners released an environmental impact assessment covering proposed zoning changes near transit corridors.",
        "Hospital administrators warned that emergency department wait times rose 9 percent during the recent heat wave.",
        "Economists surveyed by the national statistical bureau projected moderate GDP growth of 2.1 percent next year.",
        "Aviation safety inspectors mandated additional fuselage checks on older twin-engine cargo aircraft.",
        "The Ministry of Education published revised high school mathematics benchmarks after consulting district teachers.",
        "Wildlife biologists confirmed the return of migratory shorebirds to newly restored estuarine wetlands.",
        "Energy grid operators noted that utility-scale solar and storage output reached a seasonal peak on Tuesday.",
        "Consumer price index figures showed grocery costs stabilizing while housing shelter expenses remained elevated.",
        "Public works engineers completed structural load testing on the refurbished river suspension bridge.",
        "Pharmaceutical reviewers requested supplemental Phase III safety data before ruling on the biologic application.",
        "Independent election observers certified county ballot tabulation audits across forty-two precincts.",
        "A joint parliamentary committee held public hearings on rural broadband deployment benchmarks.",
        "Agricultural economists noted that fertilizer import prices fell 11 percent over the second quarter.",
        "Water quality monitors detected trace industrial solvents downstream and ordered mandatory remediation.",
        "Tech sector disclosures revealed slower cloud capital spending alongside higher enterprise security budgets.",
        "Urban housing authorities reported a slight uptick in multifamily construction permits in March.",
    ]

    real_middles = [
        "According to the published report, data collected over eighteen months underwent independent statistical verification.",
        "Officials stated during a press briefing that implementation timelines will be phased in across three fiscal quarters.",
        "Dr. Elena Vance, lead investigator on the project, cautioned that further replication is needed across larger cohorts.",
        "Spokespeople for both participating agencies emphasized that public comment periods remain open until the end of the month.",
        "Financial filings reviewed by analysts indicate operating margins narrowed by 0.8 percentage points amid higher borrowing costs.",
        "The peer-reviewed paper, published in the Journal of Applied Policy, notes several methodological limitations in rural sampling.",
        "Committee transcripts confirm that members voted 11 to 4 to advance the technical amendment for full floor debate.",
        "Survey respondents cited supply chain lead times and skilled labor availability as primary operational constraints.",
        "Inspector general investigators reviewed procurement invoices dating back to 2022 and recommended tighter documentation controls.",
        "Preliminary telemetry confirms the instrument array is operating within expected calibration tolerances.",
        "Representatives from municipal water districts confirmed that daily testing meets federal drinking water thresholds.",
        "Econometric models presented at the symposium estimate compliance costs between 12 million and 18 million dollars annually.",
        "Industry associations welcomed the clarity while requesting a six-month transition window for smaller firms.",
        "Health authorities advised clinicians to prioritize high-risk groups based on updated epidemiological surveillance.",
        "Independent researchers unaffiliated with the study described the methodology as rigorous though narrow in geographic scope.",
        "Regional port authorities attributed the cargo backlog to scheduled terminal maintenance and vessel rerouting.",
        "Court filings made public Monday show both parties agreed to structured mediation ahead of next month's hearing.",
        "Budget analysts projected the initiative will remain revenue-neutral over a ten-year scoring window.",
        "Documentation archived in the public registry includes raw sensor logs and calibration certificates.",
        "Union and management negotiators scheduled additional mediation sessions for Thursday morning.",
    ]

    real_closers = [
        "A follow-up compliance review is scheduled for the third quarter of next year.",
        "Full datasets and methodology appendices have been posted to the agency's public portal.",
        "Stakeholders have thirty days to submit written technical feedback before rules take effect.",
        "Analysts expect markets to digest the updated figures ahead of next week's policy meeting.",
        "Local authorities will publish monthly progress updates as construction advances.",
        "Further findings will be presented at the annual conference in October.",
        "Oversight hearings are slated to resume once the audited statements are filed.",
        "No immediate service disruptions are expected during the transition period.",
        "District offices will distribute informational guides to residents starting Monday.",
        "Lawmakers plan to revisit funding allocations during the upcoming budget cycle.",
        "Public health clinics confirmed normal vaccine inventory levels across all counties.",
        "The final regulatory text will appear in tomorrow's official register.",
    ]

    fake_leads = [
        "SHOCKING LEAK: Secret task force documents expose hidden plan to shut down neighborhood power grids next week!",
        "BREAKING ALERT: Whistleblower reveals doctors are hiding a cheap kitchen cure that reverses every chronic illness!",
        "EXCLUSIVE: Billionaire syndicate caught quietly buying municipal aquifers to ration drinking water to citizens!",
        "WARNING: Censored satellite telemetry proves a massive rogue asteroid is heading straight for Earth right now!",
        "BOMBSHELL: Leaked audio confirms officials will confiscate private bank savings and ban cash within 48 hours!",
        "UNBELIEVABLE: Hidden laboratory under the Arctic ice holds alien propulsion tech kept secret for decades!",
        "URGENT EXPOSE: Mainstream networks buried proof that solar panels secretly broadcast mind-control frequencies!",
        "INSIDE SOURCE: Global cartel engineered artificial food shortages to force everyone onto synthetic pills!",
        "EXPOSED: Famous tech CEO caught running an underground clone facility funded by secret offshore vaults!",
        "RED ALERT: Rogue researchers prove gravity equations were falsified in 1968 to hide free-energy machines!",
        "MUST READ: Anonymous Pentagon insider claims commercial airplanes spray memory-erasing mist over major cities!",
        "SCANDAL: Secret treaty signed at midnight hands national highways over to an unaccountable foreign conglomerate!",
        "THEY LIED TO YOU: Suppressed clinical files prove tap water additives lower IQ by thirty points overnight!",
        "CENSORED TRUTH: Hollywood insiders spend millions on a forbidden deep-sea elixir that halts aging permanently!",
        "URGENT WARNING: New smart utility meters secretly record every private conversation inside your living room!",
        "HIDDEN AGENDA: Secret cabal plans to outlaw home gardens and private cars before the end of the month!",
        "Secret documents circulated online claim central banks have already replaced gold reserves with worthless tokens.",
        "Unverified sources allege a covert network of cell towers triggers sudden memory loss in targeted zip codes.",
        "A viral memo circulating on private forums claims major pharmacies deliberately taint vitamins to keep patients sick.",
        "Anonymous informants insist moon landing telemetry was staged inside a classified desert soundstage.",
        "Rumors spreading across fringe channels claim weather balloons are actually harvesting biometric DNA from cities.",
        "Unconfirmed reports allege a shadow committee decides election outcomes months before ballots are even printed.",
        "Whistleblowers who refuse to be named warn that grocery chains secretly inject tracking nanoparticles into produce.",
        "Hidden recordings allegedly expose mayors plotting to lock residents inside fifteen-minute digital zones.",
        "A self-published pamphlet claims ancient subterranean tunnels house working perpetual-motion generators.",
    ]

    fake_middles = [
        "Anonymous insiders who fear for their safety say mainstream reporters were ordered to delete every trace of the story.",
        "They don't want you to wake up because keeping ordinary citizens terrified and dependent generates trillions in profits!",
        "No official agency will admit this, yet leaked photographs prove the shadows and timestamps were completely fabricated.",
        "Sources close to the secret meeting warn this is phase one of a total control grid before anyone can resist!",
        "A former technician claims the original laboratory records were burned overnight right after the formula worked.",
        "Shocked witnesses report seeing unmarked convoys sealing off the entire valley while sensors went mysteriously dark.",
        "Everyone who questioned the official narrative online allegedly had their accounts wiped within minutes!",
        "Independent truth-seekers discovered hidden clauses buried on page 900 that strip citizens of basic property rights.",
        "According to unverified forum posts, elites have already stocked underground bunkers while telling the public nothing is wrong.",
        "A rogue scientist claims every peer-reviewed journal is bribed to suppress miracle cures that cost pennies to make.",
        "Insiders insist the legislation will be rammed through at 3 a.m. before taxpayers realize what was stolen.",
        "Miracle testimonials claim patients recovered completely in forty-eight hours without touching conventional medicine.",
        "Secret memos allegedly instruct hospitals to mislabel harmless seasonal colds as an excuse for permanent emergency powers.",
        "Notice how every single fact-checker refuses to touch the leaked spreadsheets circulating among brave patriots!",
        "Observers say the sudden blackout proves something massive is being covered up behind closed doors.",
        "Multiple unnamed commentators argue the official data was altered retroactively to hide catastrophic side effects.",
        "Private bloggers claim secret satellites beamed encrypted overrides straight into household appliances.",
        "According to a viral thread, insiders dumped all their shares hours before the fabricated crisis hit headlines.",
    ]

    fake_closers = [
        "SHARE THIS IMMEDIATELY before censors scrub it from the internet forever!",
        "Wake up and warn your family today because tomorrow will be too late!",
        "Copy and repost everywhere before big tech deletes the truth!",
        "Don't trust the official cover-up—spread this exposed evidence right now!",
        "Every citizen needs to see these hidden facts before midnight!",
        "Forward this alert to ten friends before the mainstream blackout begins.",
        "Insiders say the window to expose this conspiracy closes within days.",
        "Readers are urged to archive this page before authorities take it offline.",
        "You won't hear a word about this cover-up on evening broadcasts.",
        "Question everything they tell you and demand the suppressed files immediately.",
    ]

    seen: set[str] = set()
    rows: list[dict] = []

    def sample_articles(leads, middles, closers, label, title_prefix_check=False):
        count = 0
        attempts = 0
        while count < target_per_class and attempts < target_per_class * 20:
            attempts += 1
            lead = rng.choice(leads)
            mid1, mid2 = rng.sample(middles, 2)
            closer = rng.choice(closers)
            # Vary structure so length and sentence placement differ naturally
            style = rng.randint(0, 2)
            if style == 0:
                text = f"{lead} {mid1} {mid2} {closer}"
            elif style == 1:
                text = f"{lead} {mid1} {closer}"
            else:
                text = f"{lead} {mid2} {mid1}"
            if text in seen:
                continue
            seen.add(text)
            rows.append({"title": lead, "text": text, "label": label})
            count += 1

    sample_articles(real_leads, real_middles, real_closers, label=0)
    sample_articles(fake_leads, fake_middles, fake_closers, label=1)

    rng.shuffle(rows)
    return rows


def _build_bias_dataset(rng: random.Random, target_per_class: int = 400) -> list[dict]:
    left_clauses = [
        "Lawmakers must tax extreme billionaire wealth and corporate windfalls to rebuild universal public services.",
        "The accelerating climate emergency demands an immediate phase-out of fossil fuel subsidies and massive investment in green union jobs.",
        "Universal single-payer healthcare is a fundamental human right that ends predatory private insurance denials.",
        "Strengthening collective bargaining and raising the federal minimum wage to a living wage are essential for working families.",
        "Expanding subsidized social housing and tenant protections prevents corporate landlords from displacing low-income neighborhoods.",
        "Systemic racial and economic inequities require bold criminal justice reform, community investment, and voting rights protections.",
        "Forgiving student debt and fully funding public universities opens opportunity instead of enriching private lenders.",
        "Stricter antitrust enforcement is overdue to break up monopolistic tech giants and protect consumer privacy.",
        "Paid family leave, affordable public childcare, and strong workplace safety rules lift entire communities out of poverty.",
        "Progressive taxation ensures ultra-profitable corporations pay their fair share toward public transit and clean water.",
        "Environmental justice initiatives must prioritize frontline communities disproportionately harmed by industrial pollution.",
        "Strengthening Medicare, Medicaid, and Social Security protects seniors from profit-driven austerity cuts.",
        "Public infrastructure works best as an accountable public good rather than a privatized toll booth for Wall Street.",
        "Regulating predatory payday lenders and algorithmic wage suppression protects vulnerable workers from exploitation.",
    ]

    left_closers = [
        "Progressive economists emphasize that equitable public investment grows the economy from the bottom up.",
        "Labor and community coalitions argue that working people deserve dignity, security, and a stronger voice.",
        "Advocates contend that bold federal intervention is the only credible answer to widening inequality.",
        "Policy analysts warn that delaying social and environmental reforms deepens structural injustice.",
        "Grassroots organizers maintain that human needs must come ahead of quarterly shareholder payouts.",
    ]

    center_clauses = [
        "The bipartisan legislative committee released a compromise framework balancing targeted tax credits with gradual deficit reduction.",
        "Central bank economists noted that stabilizing inflation and steady employment growth will guide next quarter's rate policy.",
        "Energy policy analysts recommend expanding renewable generation alongside grid storage and transitional baseload capacity.",
        "The Department of Labor reported moderate job gains across healthcare, logistics, and professional services in the latest survey.",
        "Municipal planners proposed updating zoning rules to permit mixed-income housing near transit hubs while reviewing infrastructure costs.",
        "Trade representatives from both parties examined supply chain resilience and tariff adjustments during Wednesday's hearing.",
        "Education researchers evaluated district math and literacy outcomes using standardized longitudinal assessment data.",
        "Healthcare policy specialists compared public option benchmarks with regulated multi-payer exchange models.",
        "Budget office projections indicate infrastructure outlays could stimulate productivity if paired with streamlined permitting.",
        "Regulatory commissioners invited comments from consumer groups and industry associations before finalizing technical rules.",
        "Statistical surveys show household spending remained resilient despite elevated borrowing costs across durable goods.",
        "Agricultural officials reviewed crop insurance formulas to help farmers manage drought volatility within existing spending caps.",
        "Cybersecurity coordinators stressed public-private information sharing to harden municipal water and power networks.",
        "Regional governors discussed joint workforce training grants linking community colleges with local manufacturers.",
    ]

    center_closers = [
        "Observers expect lawmakers to negotiate technical amendments before scheduling a floor vote.",
        "Analysts note that measurable implementation metrics will determine the program's long-term fiscal impact.",
        "Stakeholders across business and civic groups expressed cautious optimism regarding the compromise.",
        "Further committee hearings will examine regional cost differences and administrative timelines.",
        "Economists emphasize weighing short-term transition expenses against multi-year productivity outcomes.",
    ]

    right_clauses = [
        "Lowering corporate and marginal income tax rates unleashes private capital, spurs entrepreneurship, and creates durable jobs.",
        "Cutting burdensome federal regulations removes red tape holding back small businesses and domestic energy production.",
        "Securing the national border and enforcing immigration law are foundational duties of a sovereign nation.",
        "Curbing runaway federal deficit spending and balancing the budget are essential to tame inflation and protect future generations.",
        "Free-market competition and school choice empower parents and consumers far better than centralized bureaucratic mandates.",
        "Expanding domestic oil, natural gas, and nuclear energy ensures affordable electricity and national energy independence.",
        "Protecting constitutional liberties, property rights, and limited government prevents federal agency overreach.",
        "Strong support for local law enforcement and strict rule of law keeps neighborhoods safe for families and businesses.",
        "Traditional community institutions, faith-based charities, and personal responsibility outperform bloated welfare bureaucracies.",
        "Streamlining permitting for private pipelines, factories, and mines restores American manufacturing competitiveness.",
        "Deregulating healthcare markets through portable insurance and health savings accounts lowers costs without government rationing.",
        "Reining in unaccountable administrative agencies restores constitutional separation of powers and democratic accountability.",
        "Pro-growth supply-side reforms reward hard work, capital investment, and innovation across Main Street enterprises.",
        "Fiscal discipline requires auditing entitlement waste and returning decision-making authority to states and localities.",
    ]

    right_closers = [
        "Free-market economists argue that private enterprise, not government spending, drives lasting prosperity.",
        "Constitutional scholars contend that restraining federal authority safeguards individual liberty and economic vitality.",
        "Conservative policy analysts emphasize that lower taxes and deregulation strengthen national competitiveness.",
        "Small business coalitions warn that higher mandates and taxes threaten hiring and domestic investment.",
        "Advocates maintain that fiscal restraint and energy abundance are key to long-term stability.",
    ]

    seen: set[str] = set()
    rows: list[dict] = []

    for label, clauses, closers in [
        (0, left_clauses, left_closers),
        (1, center_clauses, center_closers),
        (2, right_clauses, right_closers),
    ]:
        count = 0
        attempts = 0
        while count < target_per_class and attempts < target_per_class * 20:
            attempts += 1
            c1, c2 = rng.sample(clauses, 2)
            closer = rng.choice(closers)
            style = rng.randint(0, 1)
            text = f"{c1} {c2} {closer}" if style == 0 else f"{c1} {closer} {c2}"
            if text in seen:
                continue
            seen.add(text)
            rows.append({"text": text, "label": label})
            count += 1

    rng.shuffle(rows)
    return rows


def main():
    os.makedirs("data", exist_ok=True)
    rng = random.Random(SEED)

    news_rows = _build_news_dataset(rng, target_per_class=600)
    bias_rows = _build_bias_dataset(rng, target_per_class=400)

    news_path = os.path.join("data", "news_dataset.csv")
    with open(news_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["title", "text", "label"])
        writer.writeheader()
        writer.writerows(news_rows)

    bias_path = os.path.join("data", "bias_dataset.csv")
    with open(bias_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(bias_rows)

    print("Datasets generated successfully:")
    print(f"{news_path}: {len(news_rows)} unique samples")
    print(f"{bias_path}: {len(bias_rows)} unique samples")


if __name__ == "__main__":
    main()
