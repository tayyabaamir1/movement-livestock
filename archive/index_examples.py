import pandas as pd

# Load the data
cphcodes = pd.read_csv("data/countyparishcodes.csv")
print("Original DataFrame shape:", cphcodes.shape)
print("Original index:", cphcodes.index[:5])

# Method 1: Reset index to create a new 0-based sequential index
df1 = cphcodes.copy()
df1.reset_index(drop=True, inplace=True)
print("\nMethod 1 - Reset index (0-based):")
print("Index:", df1.index[:5])

# Method 2: Create a custom numbered index starting from 1
df2 = cphcodes.copy()
df2.index = range(1, len(df2) + 1)
print("\nMethod 2 - Custom index (1-based):")
print("Index:", df2.index[:5])

# Method 3: Set index using an existing column (e.g., parishcode)
df3 = cphcodes.copy()
df3.set_index("parishcode", inplace=True)
print("\nMethod 3 - Set index using column 'parishcode':")
print("Index:", df3.index[:5])

# Method 4: Create a multi-level index using multiple columns
df4 = cphcodes.copy()
df4.set_index(["countycode", "parishcode"], inplace=True)
print("\nMethod 4 - Multi-level index:")
print("Index:", df4.index[:5])

# Method 5: Add a completely new numbered column and use it as index
df5 = cphcodes.copy()
df5["cph_id"] = range(10001, 10001 + len(df5))  # Start from 10001
df5.set_index("cph_id", inplace=True)
print("\nMethod 5 - New column as index (starting from 10001):")
print("Index:", df5.index[:5])

# Method 6: Create random unique IDs
import random

df6 = cphcodes.copy()
random_ids = random.sample(range(100000, 999999), len(df6))
df6["random_id"] = random_ids
df6.set_index("random_id", inplace=True)
print("\nMethod 6 - Random unique IDs:")
print("Index:", df6.index[:5])
