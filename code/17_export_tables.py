import os, zipfile, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
O = OUTDIR + 'policy/'
SRC = pd.DataFrame([
 ('S1', 'RBI', 'Monetary Policy Report, Oct 2025, Balance of Risks', 'Oil +10% → inflation +30 bps, growth −15 bps; INR 5% weaker → inflation +35 bps, growth +25 bps; global growth −100 bps → growth −30, inflation −15; food ±50 bps', 'https://www.rbi.org.in/Scripts/BS_ViewBulletin.aspx?Id=23707', 'read (primary)'),
 ('S2', 'RBI', 'Patra, Bhattacharyya, John, Kumar, "Monetary Policy Transmission in India: The Recent Experience", RBI Bulletin 21 Oct 2024 (QPM)', '250 bps since May 2022 lowered aggregate demand and headline inflation by 160 bps each till Q2 FY25', 'https://www.rbi.org.in/Scripts/BS_ViewBulletin.aspx?Id=22929', 'read (primary)'),
 ('S3', 'RBI', 'Patra, Khundrakpam, John, RBI WP 02/2018, exchange rate pass-through', '1% change in exchange rate → about 15 bps headline CPI inflation (average, non-linear)', 'https://www.rbi.org.in/scripts/PublicationsView.aspx?Id=18106', 'read (primary)'),
 ('S4', 'RBI', 'Pratap & Sonna, "The Long Shadow of Federal Reserve\'s Actions", RBI Bulletin 17 Feb 2023', 'After 2008, a US rate shock lowers India output and inflation (significant); full sample inflation effect not significant; no sizes', 'https://www.rbi.org.in/Scripts/BS_ViewBulletin.aspx?Id=21604', 'read (primary)'),
 ('S5', 'RBI research (via news)', 'Kundu, Tewari, Bhattacharyya, "Revisiting the Oil Price and Inflation Nexus in India", RBI Bulletin Jul 2025', 'Oil +10% → headline inflation about +20 bps (same period)', 'https://www.businesstoday.in/amp/latest/economy/story/crude-oil-shock-10-price-spike-can-push-inflation-up-20-bps-says-rbi-research-485970-2025-07-23', 'read (secondary; RBI PDF blocked)'),
 ('S6', 'RBI MPC', 'MPC 4 Dec 2026 (Business Standard)', 'Repo +50 bps to 6.00%; CPI FY27 5.3%, Q3 6.3, Q4 6.1, Q1 FY28 5.8, Q2 FY28 5.3; GDP FY27 7.5%, Q2 FY28 7.3%; food the main driver', 'https://www.business-standard.com/economy/news/rbi-mpc-raises-fy27-inflation-forecast-to-5-3-projects-gdp-growth-at-7-5-126120400215_1.html', 'read'),
 ('S7', 'RBI MPC', 'MPC Oct 2026 (DMI Finance note)', 'Repo +25 bps to 5.50%; CPI FY27 5.2%; GDP 7.1%', 'https://www.dmifinance.in/wp-content/uploads/2026/10/RBI-Policy-Review_Report_October-2026.pdf', 'read'),
 ('S8', 'MoSPI', 'CPI base 2024, first press release 12 Feb 2026 (PIB)', 'Food and beverages weight 36.753% (2012 like-for-like 42.617%; 2012 group 45.86%)', 'https://static.pib.gov.in/WriteReadData/specificdocs/documents/2026/feb/doc2026212787501.pdf', 'read (primary)'),
 ('S9', 'CEIC (MoSPI data)', 'CPI 2012 item weights', 'Petrol for vehicle 2.187%, diesel for vehicle 0.148%', 'https://www.ceicdata.com/en/india/consumer-price-index-2012100-miscellaneous-weights', 'read'),
 ('S10', 'News', 'Business Today 22 May 2022', 'Delhi petrol ₹105.41 → ₹96.72; diesel ₹96.67 → ₹89.62', 'https://www.businesstoday.in/amp/latest/economy/story/fuel-rate-today-petrol-price-cut-by-rs-869-diesel-by-rs-705-334558-2022-05-22', 'read'),
 ('S11', 'India Ratings (via news)', 'Business Standard 23 May 2022, Devendra Pant', 'Excise cut: 20-25 bps direct, ~40 bps FY average with indirect; cost ₹1 trillion a year (FM)', 'https://www.business-standard.com/amp/article/economy-policy/fuel-duty-cuts-likely-to-help-ease-retail-inflation-by-up-to-25-bps-122052300009_1.html', 'read'),
 ('S12', 'RBI (via news)', 'RBI Bulletin Aug 2022, FMOD staff (Business Standard 18 Aug 2022)', 'Reserve drawdown ≈ $56 bn to 29 Jul 2022; intervention goals met', 'https://www.business-standard.com/amp/article/finance/forex-market-intervention-aims-met-with-lower-fall-in-reserves-rbi-article-122081801322_1.html', 'read'),
 ('S13', 'Economists (news)', 'Business Standard 3 Sep 2023: C Rangarajan, Anil K Sood, Madan Sabnavis, FM Sitharaman', 'Supply measures for item-led food inflation; rates alone not enough; RBI cannot directly lower food prices', 'https://www.business-standard.com/amp/economy/news/the-war-on-inflation-many-ways-to-skin-a-cat-but-which-is-most-effective-123090300461_1.html', 'read'),
 ('S14', 'ICRA', 'Aditi Nayar, Business Standard 10 Nov 2026', 'FY27 fiscal gap ~₹2.9 trillion (0.7% GDP); ₹1/l excise = ₹15,000-16,000 crore a year; slippage ~20 bps over 4.3% target', 'https://www.business-standard.com/amp/opinion/columns/oil-shock-strains-fy27-finances-but-buffers-may-contain-fiscal-slippage-126111000994_1.html', 'read'),
 ('S15', 'ORF', 'Arya Roy Bardhan, 3 Dec 2026', 'Core 3.8% Oct; household expectations 10%; credit growth 19.1% Sep; unemployment 4.9% Oct; advice: +25 bps then pause, risk weights on unsecured credit', 'https://www.orfonline.org/expert-speak/high-inflation-higher-growth-india-s-situationship-with-monetary-policy', 'read'),
 ('S16', 'Economists (Bloomberg/BS)', 'Business Standard 16 Nov 2026: Nayar (ICRA), Bhandari (HSBC), Arora (Emkay), Javadekar (Shriram)', 'Dec hike expected; 50-75 bps more possible; rupee hit ~97; FPI net outflow ~$23 bn', 'https://www.business-standard.com/amp/economy/news/india-braces-for-higher-interest-rates-as-inflation-oil-prices-rise-126111600055_1.html', 'read'),
 ('S17', 'Commentary', 'S Adikesavan, Onmanorama 30 Nov 2026', 'Oct CPI 6.09%; buffer stocks ~602 lakh t; Price Stabilisation Fund ~₹5,000 crore; suggests ₹10,000-20,000 crore', 'https://www.onmanorama.com/news/economix/2026/11/30/inflation-gathering-storm-over-indian-economy.html', 'read (opinion)'),
], columns=['id', 'type', 'source', 'what it says (as read)', 'link', 'status'])
GAP = pd.DataFrame([
 ('RBI Bulletin Jul 2025 oil-inflation article (primary PDF)', 'page asked for a human check', 'https://rbidocs.rbi.org.in/rdocs/Bulletin/PDFs/02ART23072025736B9DF695C346EEBA849F698A3E604D.PDF'),
 ('RBI MPR Oct 2026, Box V.1 "Crude Oil Price Shocks" numbers', 'box text not in the readable page', 'https://www.rbi.org.in/scripts/bs_viewbulletin.aspx?Id=24513'),
 ('RBI Bulletin Aug 2024 "Are food prices spilling over" (food → core)', 'link redirects to RBI home page', 'https://website.rbi.org.in/documents/87730/110466867/Are+Food+Prices+Spilling+Over+AUG+24.pdf'),
 ('CPI 2024-base item weights for petrol and diesel', 'MoSPI PDF did not open', 'https://www.mospi.gov.in/uploads/documents/documents/1769670534541-Export_report_CPI.pdf'),
 ('RBI QPM quarter-by-quarter path of a rate hike', 'only in a chart image (Chart 6)', 'https://www.rbi.org.in/Scripts/BS_ViewBulletin.aspx?Id=22929'),
 ('Employment / unemployment series (PLFS)', 'not built into the model; growth used instead', 'MoSPI PLFS quarterly bulletins (no link checked)'),
 ('Monthly fiscal deficit series', 'not built', 'CGA monthly accounts (no link checked)'),
 ('FPI debt flows, retail fuel price series, import price index', 'not found earlier (stage 1)', 'NSDL FPI monitor; PPAC (no links checked)'),
], columns=['missing item', 'why', 'where it is'])
SRC.to_csv(O + 'stats/sources.csv', index=False); GAP.to_csv(O + 'stats/data_gaps.csv', index=False)
with pd.ExcelWriter(O + 'policy_optimisation.xlsx') as xw:
    pd.DataFrame({'Note': ['Stage 6: policy levers, 60 combinations, packages, sources, data gaps.', 'Horizon about 12 months. Effects added linearly (assumption).',
                           'Literature values are point values without CI unless the source gives one. Food-measure effect is an assumption (halve a 5 pp food shock).',
                           'Loss weights are judgement: (CPI−4)², GDP loss², fiscal cost², (reserves used/10)². Limits: GDP loss ≤0.25 pp, fiscal ≤0.30% GDP, reserves ≤10%.']}).to_excel(xw, sheet_name='README', index=False)
    for f, sh in [('policy_levers', 'Levers'), ('repo_lever_lp', 'Repo_own_LP'), ('policy_packages', 'Packages'), ('policy_best', 'Best_by_rule'), ('policy_combinations', 'All_combinations'), ('sources', 'Sources'), ('data_gaps', 'Data_gaps')]:
        pd.read_csv(O + f'stats/{f}.csv').to_excel(xw, sheet_name=sh, index=False)
x = pd.ExcelFile(O + 'policy_optimisation.xlsx'); print({s: pd.read_excel(x, s).shape for s in x.sheet_names})
