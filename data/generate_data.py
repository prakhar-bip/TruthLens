import pandas as pd
import random
import os

# Create data directory if it doesn't exist
os.makedirs("data", exist_ok=True)

# ----------------- FAKE vs REAL NEWS GENERATION -----------------
real_headlines = [
    "Government announces new environmental protection policy for national parks.",
    "Bipartisan committee proposes economic bill to lower small business taxes.",
    "Local health authorities report decline in seasonal flu cases this month.",
    "Scientists observe significant changes in deep-sea thermal vent ecosystems.",
    "International trade summit concludes with agreements on technological standards.",
    "City council votes to approve funding for public transit expansion.",
    "Major tech firm releases quarterly financial earnings report showing stable growth.",
    "National space agency launches advanced weather monitoring satellite.",
    "Study shows moderate exercise improves cognitive function in older adults.",
    "Agricultural experts predict stable crop yields for the upcoming season.",
    "Federal reserve decides to maintain current interest rates after meeting.",
    "Ministry of Education introduces updated science curriculum for high schools.",
    "Wildlife conservation group establishes new sanctuary for endangered species.",
    "Renewable energy capacity increased by fifteen percent globally last year.",
    "Automotive industry indicators suggest steady shift toward electric vehicles."
]

real_bodies = [
    "According to official statements, the policy aims to safeguard biodiversity and improve visitor management. Officials stated that public consultations will begin next month to gather feedback.",
    "A spokesperson from the committee reported that the legislation is designed to simplify tax filings for enterprises earning under two million dollars. The bill received praise from several industry advocates.",
    "Data published by regional clinics indicates that active infections decreased by twenty percent compared to the previous quarter. Health experts attribute the decline to increased vaccination rates.",
    "Researchers from the oceanographic institute documented the presence of several previously unidentified species near the hydrothermal vents. The findings were published in a peer-reviewed scientific journal.",
    "The delegates reached consensus on common protocols for data privacy and cross-border electronic trade. Representatives from thirty nations signed the memorandum of understanding.",
    "The municipal government allocated forty million dollars to build two new light rail lines and purchase twenty electric buses. Construction is scheduled to begin early next year.",
    "The company's chief financial officer reported a three percent increase in revenue, citing strong demand for cloud services. The performance aligned with consensus market expectations.",
    "The satellite successfully entered orbit and transmitted its first telemetry data to the ground station. Meteorologists expect the data to enhance weather forecasting accuracy.",
    "The clinical trial monitored three hundred participants over a twelve-month period. The results demonstrated measurable improvements in memory recall and executive functions.",
    "Weather patterns and soil moisture levels suggest normal production levels, which experts say will stabilize domestic commodity prices. The report was compiled by agricultural analysts.",
    "The central bank stated that inflation indicators remain close to target levels, justifying the decision to hold rates steady. Economists suggest this reflects a cautious approach to growth.",
    "The new syllabus focuses on practical laboratory experiments and introducing basic coding concepts. The changes will be rolled out gradually across schools starting in autumn.",
    "The protected area covers ten thousand hectares of critical habitat, providing a safe corridor for migratory mammals. Funding was secured through public-private partnerships.",
    "Statistical reviews highlight that solar and wind power installations reached record highs in multiple regions. Analysts point to falling production costs as a primary driver.",
    "Industry reports show that market share for hybrid and electric models grew significantly. Manufacturers are expanding production facilities to meet the rising consumer demand."
]

fake_headlines = [
    "SHOCKING TRUTH: Hidden government project exposed by anonymous whistleblower!",
    "Miracle cure for all diseases discovered but secret society is blocking it!",
    "Billionaire secretly buys entire city's water supply to control population!",
    "Unbelievable conspiracy: Moon landing was actually filmed in a secret desert base!",
    "ALERT: Major scientific discovery proves that gravity is a complete hoax!",
    "Secret documents reveal plans to replace all cash currency with mind control chips by next month!",
    "EXCLUSIVE: Celebrities are using a secret youth serum harvested from rare deep-sea monsters!",
    "WARNING: Scientists warn that a giant comet is heading directly for us and governments are hiding it!",
    "Mysterious ancient ruins found under the polar ice caps contain advanced alien technology!",
    "Leaked audio proves politicians are planning to ban private cars by the end of the week!"
]

fake_bodies = [
    "You won't believe what they are hiding from us! An anonymous insider revealed that the authorities have been running a secret experiment since 1999. The mainstream media is completely silent about this!",
    "A secret laboratory developed the ultimate medicine, but big corporations paid them off to burn all files. They don't want you to know the truth because keeping people sick makes them billions!",
    "Insiders claim a wealthy industrialist has finalized plans to purchase the local water supply system. Sources warn that this is the first phase of a global plan to control resource distribution.",
    "Newly analyzed photographs prove that the shadows do not align properly. Experts who refuse to be named claim the entire event was staged using high-powered studio lights on a set.",
    "A rogue researcher claims that the force we feel is actually electromagnetic radiation controlled by a network of secret towers. His research papers were immediately removed from public view.",
    "A leaked memo from a private meeting details a plan to eliminate physical banknotes within thirty days. Citizens will be forced to accept bio-implants that track every single transaction.",
    "Hollywood elite are reportedly spending millions on a highly controversial chemical compound. The substance is said to reverse aging instantly, but the source remains highly classified.",
    "Top-secret telemetry files show a massive object approaching Earth on a collision course. Informants say that world leaders have already built underground bunkers while ignoring the public.",
    "Explorers drilling in remote locations discovered massive metallic structures emitting strange signals. Government officials immediately sealed off the site, claiming it was a routine science operation.",
    "A private recording captures officials discussing an immediate ban on all combustion engines. Sources say the law will be implemented overnight to prevent public protest and resistance."
]

# Create synthetic real/fake datasets
real_samples = []
for i in range(150):
    headline = random.choice(real_headlines)
    body = random.choice(real_bodies)
    # Add minor variations
    text = f"{headline} {body} Reporting from official sources, this event represents a standard development in the sector."
    real_samples.append({"title": headline, "text": text, "label": 0})

fake_samples = []
for i in range(150):
    headline = random.choice(fake_headlines)
    body = random.choice(fake_bodies)
    # Add clickbait variations
    text = f"{headline} !!! {body} SHARE THIS BEFORE IT IS TAKEN DOWN! THE TRUTH IS OUT THERE!"
    fake_samples.append({"title": headline, "text": text, "label": 1})

df_news = pd.DataFrame(real_samples + fake_samples)
df_news = df_news.sample(frac=1, random_state=42).reset_index(drop=True)
df_news.to_csv("data/news_dataset.csv", index=False)


# ----------------- POLITICAL BIAS GENERATION -----------------
left_snippets = [
    "We must stand together to combat corporate greed and protect the working class from predatory practices.",
    "The climate crisis requires an immediate green transition, funded by taxing the wealthiest corporations.",
    "Universal healthcare is a fundamental human right, and we must dismantle the private insurance monopoly.",
    "Investing in public education and raising the minimum wage are critical to addressing systemic economic inequality.",
    "The government has a responsibility to protect marginalized communities and expand social safety nets.",
    "Strong labor unions are the backbone of a fair economy, allowing workers to negotiate for living wages.",
    "Affordable housing initiatives must be prioritized to prevent displacement and gentrification in urban areas.",
    "Subsidizing green energy initiatives will create millions of jobs while protecting our shared environment.",
    "Reforming the justice system is essential to eliminate racial disparities and end mass incarceration.",
    "Public wealth should be reinvested into community services, healthcare, and progressive social infrastructure."
]

center_snippets = [
    "The legislative committee announced a bipartisan compromise that addresses both fiscal responsibility and public spending.",
    "Analysts suggest that market stability will depend on the upcoming interest rate adjustments by the federal reserve.",
    "The department of labor released its monthly employment report, showing steady job growth across multiple sectors.",
    "A balanced approach to energy policy involves supporting renewable development while ensuring grid reliability.",
    "Economic indicators show that both tax policies and consumer spending play critical roles in national development.",
    "The municipal council voted to review zoning laws to accommodate both commercial growth and residential developments.",
    "The summit brought together business leaders and policy makers to discuss trade agreements and technical standards.",
    "Statisticians report that inflation has stabilized, which may lead to consistent growth patterns in the next quarter.",
    "The educational board is evaluating curriculum revisions based on performance data from local school districts.",
    "Experts emphasize that addressing Infrastructure needs requires cooperation between public agencies and private contractors."
]

right_snippets = [
    "Reducing government regulations is essential to encourage innovation and restore free enterprise competitiveness.",
    "Securing the national border must be the top priority to ensure sovereignty and national security.",
    "Lowering corporate and individual tax rates stimulates investment, creating jobs and economic prosperity.",
    "Protecting individual liberty and personal responsibility is the foundation of a free and prosperous society.",
    "Government overreach in the private sector consistently leads to inefficiency and bureaucratic bloat.",
    "Traditional family values and local community governance are the building blocks of national strength.",
    "Enforcing the rule of law and supporting law enforcement is critical to maintaining safe neighborhoods.",
    "Free market solutions, rather than government mandates, are the most effective way to drive progress and development.",
    "Fiscal discipline and reducing the national debt are vital to protect our country's economic future.",
    "The constitution protects individual rights from federal intrusion, and we must preserve these founding principles."
]

bias_samples = []
# Left = 0, Center = 1, Right = 2
for i in range(100):
    snippets = random.sample(left_snippets, 2)
    text = " ".join(snippets) + f" According to progressive advocates, policy measures must prioritize equality and public welfare."
    bias_samples.append({"text": text, "label": 0})

for i in range(100):
    snippets = random.sample(center_snippets, 2)
    text = " ".join(snippets) + f" The official report states that stakeholders are working to find a balanced compromise."
    bias_samples.append({"text": text, "label": 1})

for i in range(100):
    snippets = random.sample(right_snippets, 2)
    text = " ".join(snippets) + f" Conservative analysts argue that liberty and market-driven solutions must be preserved."
    bias_samples.append({"text": text, "label": 2})

df_bias = pd.DataFrame(bias_samples)
df_bias = df_bias.sample(frac=1, random_state=42).reset_index(drop=True)
df_bias.to_csv("data/bias_dataset.csv", index=False)

print("Datasets generated successfully:")
print(f"data/news_dataset.csv: {len(df_news)} samples")
print(f"data/bias_dataset.csv: {len(df_bias)} samples")
