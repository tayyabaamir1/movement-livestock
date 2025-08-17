import csv
from collections import defaultdict

DATA_FILE = "data/movement-data.csv"


# Helper: get farm CPHs from main.py logic (farms are the first 10 unique CPHs in the data)
def get_farms():
    farms = set()
    with open(DATA_FILE, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if len(farms) < 10:
                farms.add(row["from_location"])
            if len(farms) == 10:
                break
    return farms


def main():
    farm_movements = defaultdict(int)
    farms = get_farms()
    with open(DATA_FILE, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["from_location"] in farms:
                farm_movements[row["from_location"]] += 1
    print("Movements per farm:")
    for farm, count in farm_movements.items():
        print(f"  {farm}: {count}")


if __name__ == "__main__":
    main()
