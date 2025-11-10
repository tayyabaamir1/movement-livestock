"""Edit the ccppp.csv file:

We need columns: countycode, countyname, parishcode, parishname


"""

import pandas as pd
import numpy as np

og = pd.read_csv("codes.csv")
df = pd.DataFrame(columns=["countycode", "county", "parishcode", "parish"])
df["countycode"] = og["LAD22CD"]
df["county"] = og["LAD22NM"]
df["parishcode"] = og["PAR22CD"]
df["parish"] = og["PAR22NM"]
df.set_index("countycode", inplace=True)
df.sort_index(inplace=True)
df.to_csv("data/countyparishcodes.csv")
