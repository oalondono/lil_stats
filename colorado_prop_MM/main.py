# %%
import requests
import json
import os
from dotenv import load_dotenv
load_dotenv()
import pandas as pd
from pathlib import Path
import lxml
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import statsmodels.api as sm

# %% get demographic data for counties in Colorado using the Census API
# main focus will be on household income.
census_api_key = os.environ.get("CENSUS_API_KEY")
variable = "DP03"
where = f"county:*&in=state:08" # all counties in colorado
url = f"http://api.census.gov/data/2023/acs/acs5/profile?get=group({variable})&for={where}&key={census_api_key}"
response = requests.get(url)
data = response.json()
# %%
# convert the data to a pandas dataframe
df = pd.DataFrame(data[1:], columns=data[0])
# %%
''' Filter for the following vars [percent income and benefits in 2023 dollars]:
DP03_0051E: Total households
DP03_0052PE: % < $10,000
DP03_0053PE: % $10,000 to $14,999
DP03_0054PE: % $15,000 to $24,999
DP03_0055PE: % $25,000 to $34,999
DP03_0056PE: % $35,000 to $49,999
DP03_0057PE: % $50,000 to $74,999
DP03_0058PE: % $75,000 to $99,999
DP03_0059PE: % $100,000 to $149,999
DP03_0060PE: % $150,000 to $199,999
DP03_0061PE: % $200,000 or more
DP03_0062E: Median
'''
variables = ["NAME", "state", "county", "GEO_ID", "DP03_0051E","DP03_0062E"]
for i in range(51, 62):
    variables += [f"DP03_{i:04d}PE"]

df_county_census = df[variables].astype(float, errors='ignore')

# %% transform election results from 
# https://results.enr.clarityelections.com/CO/124409/

path = os.path.join(Path(__file__).parent,'CO_election_results_11_8.xml')
df_yes_votes = pd.read_xml(path,
                       xpath="/ElectionResult/Contest[@key='2001']/Choice[@key='99']/VoteType/*"
                       )
df_no_votes = pd.read_xml(path,
                       xpath="/ElectionResult/Contest[@key='2001']/Choice[@key='100']/VoteType/*"
                       )
# %%
df_votes = pd.merge(df_yes_votes, df_no_votes, on="name", suffixes=("_yes", "_no"))
df_votes["name"] = df_votes["name"] + " County, Colorado"
df_votes["total_votes"] = df_votes["votes_yes"] + df_votes["votes_no"]
df_votes["percent_yes"] = df_votes["votes_yes"] / df_votes["total_votes"] * 100
df_votes["percent_no"] = df_votes["votes_no"] / df_votes["total_votes"] * 100   
# %%
df_final = pd.merge(df_county_census, df_votes[["name", "percent_yes", "percent_no"]], left_on="NAME", right_on="name")

# %%
df_final['DP03_0062E'] = pd.to_numeric(df_final['DP03_0062E'], errors='coerce')
g = sns.regplot(data=df_final, x="DP03_0062E", y="percent_no", ci=None)

# FacetGrid has its own .set() method that passes perfectly
g.set(xlabel="% of Households with Income $200,000 or more", 
      ylabel="% No Votes", 
      ylim=(0, 100))

# %%
g = sns.displot(data=df_final, x="DP03_0061PE", y="percent_no")
sns.regplot(data=df_final, x="DP03_0061PE", y="percent_no", 
            scatter=False, ax=g.ax, color='blue', ci=None)
g.set(xlabel="% of Households with Income $200,000 or more", 
      ylabel="% No Votes on Prop MM", 
      ylim=(0, 100))
# %%

df_final['DP03_0062E'] = pd.to_numeric(df_final['DP03_0062E'], errors='coerce')
g = sns.displot(data=df_final, x="DP03_0062E", y="percent_no")
sns.regplot(data=df_final, x="DP03_0062E", y="percent_no", 
            scatter=False, ax=g.ax, color='blue', ci=None)
fmt = '${x:,.0f}' 
tick = ticker.StrMethodFormatter(fmt)

# Apply it to the x-axis of the displot
g.ax.xaxis.set_major_formatter(tick)
# FacetGrid has its own .set() method that passes perfectly
g.set(xlabel="Median Household Income", 
      ylabel="% No Votes on Prop MM",
      ylim=(0, 100))
# %%

g= sns.residplot(data=df_final, x="DP03_0062E", y="percent_no", lowess=True)
# %%
model = sm.OLS(df_final["percent_no"], df_final["DP03_0062E"]).fit()

# Get the residuals
residuals = model.resid

# Plot the histogram of the residuals
sns.histplot(x=residuals, kde=True) 
# %%
fig = sm.qqplot(residuals, line='45')
plt.show()# %%

# %%
