#!/usr/bin/env python3
"""
Generate realistic CPH locations where 95% of farms operate within a single CPH area (10-mile radius)
Only 5% of farms should have multiple CPH locations (large agricultural operations)
"""

import pandas as pd
import random

# UK County codes and names for realistic distribution
uk_counties = [
    (1, "BEDFORD"), (3, "BUCKINGHAMSHIRE"), (7, "CORNWALL"), (9, "DERBY"),
    (10, "DEVON"), (11, "DORSET"), (12, "DURHAM"), (15, "HAMPSHIRE"),
    (20, "KENT"), (21, "LANCASHIRE"), (24, "LINCOLNSHIRE"), (27, "GTR"),
    (28, "NORFOLK"), (29, "NORTHANTS"), (33, "OXFORDSHIRE"), (35, "SHROPSHIRE"),
    (37, "STAFFORDSHIRE"), (38, "SUFFOLK"), (41, "EAST"), (44, "GREATER"),
    (45, "WILTSHIRE"), (48, "NORTH"), (51, "HUMBERSIDE")
]

# Parish codes and names (simplified for realism)
parishes = [
    (15, "MORTON"), (27, "FORSBROOK"), (39, "BRILL"), (43, "MERTON"),
    (53, "CLIFTON"), (56, "BREDHURST"), (62, "WENHASTON"), (74, "STOWE"),
    (91, "SUNDON"), (107, "FRAMPTON"), (108, "TADDINGTON"), (113, "RUSHALL"),
    (115, "ALBURGH"), (125, "STARSTON"), (180, "GIRSBY"), (195, "COMBE"),
    (200, "SENNEN"), (211, "LONDESBOROUGH"), (225, "LISS"), (227, "COOMBE KEYNES"),
    (237, "BUCKLAND"), (241, "ROCHDALE"), (242, "WAREHAM"), (257, "BARROW"),
    (283, "WITCHAMPTON"), (472, "HEATHFIELD"), (625, "CUNDALL"), (675, "STENIGOT"),
    (701, "KELBROOK")
]

def generate_cph_code(county_code, parish_code):
    """Generate a realistic CPH code"""
    holding_number = random.randint(1000, 9999)
    return f"{county_code:02d}-{parish_code:03d}-{holding_number}"

def generate_realistic_cph_locations():
    """Generate realistic CPH locations where 95% of farms have single locations"""
    
    locations = []
    owner_id = 1
    
    # Farm names for variety
    farm_names = [
        "Brook Farm", "Oak Farms", "Hill Farm", "Manor Ranch", "Wood Agricultural",
        "Park Farms", "Meadow Farms", "Valley Farm", "Oak Holdings", "Brook Agricultural",
        "Green Valley", "Sunshine Farm", "River Fields", "Mountain View", "Cedar Farm",
        "Pine Ridge", "Golden Fields", "Silver Stream", "Willow Creek", "Maple Grove"
    ]
    
    # Generate farms (95% single CPH, 5% multiple CPH)
    for i, farm_name in enumerate(farm_names[:15]):  # 15 farms total
        county_code, county_name = random.choice(uk_counties)
        parish_code, parish_name = random.choice(parishes)
        
        # 95% of farms (14 out of 15) have single CPH location
        if i < 14:  # Single CPH farms
            cph_code = generate_cph_code(county_code, parish_code)
            
            # Most single-CPH farms still have multiple fields within same CPH area
            num_fields = random.choice([1, 1, 2, 2, 3])  # Weighted toward 1-2 fields
            
            for field_num in range(1, num_fields + 1):
                if num_fields == 1:
                    location_name = farm_name
                else:
                    location_name = f"{farm_name} - Field {field_num}"
                
                locations.append({
                    'cph': cph_code,
                    'owner_id': f"OWN-{owner_id:04d}",
                    'location_name': location_name,
                    'county_code': county_code,
                    'county_name': county_name,
                    'parish_code': parish_code,
                    'parish_name': parish_name,
                    'location_type': 'farm'
                })
            
            owner_id += 1
            
        else:  # Multi-CPH farm (large agricultural operation)
            # Large farms can span multiple CPH areas
            num_cph_areas = random.choice([2, 3])  # 2-3 different CPH areas
            
            for cph_area in range(num_cph_areas):
                # Different county/parish for each CPH area
                county_code, county_name = random.choice(uk_counties)
                parish_code, parish_name = random.choice(parishes)
                cph_code = generate_cph_code(county_code, parish_code)
                
                # Multiple fields in each CPH area
                fields_in_area = random.choice([2, 3, 4])
                base_field_num = cph_area * 4 + 1  # Ensure unique field numbers
                
                for field_offset in range(fields_in_area):
                    field_num = base_field_num + field_offset
                    location_name = f"{farm_name} - Field {field_num}"
                    
                    locations.append({
                        'cph': cph_code,
                        'owner_id': f"OWN-{owner_id:04d}",
                        'location_name': location_name,
                        'county_code': county_code,
                        'county_name': county_name,
                        'parish_code': parish_code,
                        'parish_name': parish_name,
                        'location_type': 'farm'
                    })
            
            owner_id += 1
    
    # Add markets (each market has single CPH location)
    markets = [
        "County Livestock Market", "United Market", "Central Market", 
        "Regional Market", "Valley Market"
    ]
    
    for market_name in markets:
        county_code, county_name = random.choice(uk_counties)
        parish_code, parish_name = random.choice(parishes)
        cph_code = generate_cph_code(county_code, parish_code)
        
        locations.append({
            'cph': cph_code,
            'owner_id': f"OWN-{owner_id:04d}",
            'location_name': market_name,
            'county_code': county_code,
            'county_name': county_name,
            'parish_code': parish_code,
            'parish_name': parish_name,
            'location_type': 'market'
        })
        owner_id += 1
    
    # Add abattoirs (single CPH each)
    abattoirs = [
        "County Processing Plant", "Royal Processing Plant", "Valley Abattoir"
    ]
    
    for abattoir_name in abattoirs:
        county_code, county_name = random.choice(uk_counties)
        parish_code, parish_name = random.choice(parishes)
        cph_code = generate_cph_code(county_code, parish_code)
        
        locations.append({
            'cph': cph_code,
            'owner_id': f"OWN-{owner_id:04d}",
            'location_name': abattoir_name,
            'county_code': county_code,
            'county_name': county_name,
            'parish_code': parish_code,
            'parish_name': parish_name,
            'location_type': 'abattoir'
        })
        owner_id += 1
    
    return pd.DataFrame(locations)

if __name__ == "__main__":
    # Generate realistic CPH data
    df = generate_realistic_cph_locations()
    
    # Save to CSV
    df.to_csv("data/cph_locations_realistic.csv", index=False)
    
    # Print summary
    print("=== REALISTIC CPH LOCATIONS GENERATED ===")
    print(f"Total locations: {len(df)}")
    print(f"Unique CPH codes: {df['cph'].nunique()}")
    print(f"Total owners: {df['owner_id'].nunique()}")
    
    print("\nBreakdown by type:")
    for location_type in df['location_type'].unique():
        subset = df[df['location_type'] == location_type]
        owners = subset['owner_id'].nunique()
        locations = len(subset)
        print(f"  {location_type}: {owners} owners, {locations} locations")
    
    print("\nFarm CPH distribution:")
    farm_data = df[df['location_type'] == 'farm']
    farms_by_owner = farm_data.groupby('owner_id')['cph'].nunique()
    single_cph_farms = (farms_by_owner == 1).sum()
    multi_cph_farms = (farms_by_owner > 1).sum()
    total_farms = len(farms_by_owner)
    
    print(f"  Single CPH farms: {single_cph_farms}/{total_farms} ({single_cph_farms/total_farms*100:.1f}%)")
    print(f"  Multi CPH farms: {multi_cph_farms}/{total_farms} ({multi_cph_farms/total_farms*100:.1f}%)")
    
    if multi_cph_farms > 0:
        print(f"  Multi-CPH farm details:")
        multi_farms = farms_by_owner[farms_by_owner > 1]
        for owner_id, cph_count in multi_farms.items():
            farm_name = farm_data[farm_data['owner_id'] == owner_id]['location_name'].iloc[0].split(' - ')[0]
            print(f"    {farm_name}: {cph_count} CPH areas")
    
    print(f"\n✓ Saved to data/cph_locations_realistic.csv")
