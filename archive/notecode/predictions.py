for i in missingmovements:
    first = df[df["movement_id"] == i]
    second = df[df["movement_id"] == i + 1]
    animal_type = first.iloc[0]["animal_type"]
    from_farm = first.iloc[0]["from_location"]
    to_farm = first.iloc[0]["to_location"]
