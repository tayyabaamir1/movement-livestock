#!/usr/bin/env python3
"""
Generate realistic livestock movement data using the new CPH structure where:
- 95% of farms operate within single CPH areas (10-mile radius)
- Only 5% are large multi-CPH operations
- Movements respect the realistic geographic constraints
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Load the realistic CPH locations
cph_df = pd.read_csv("data/cph_locations.csv")

# Animal types and their characteristics
ANIMAL_TYPES = {
    'pig': {'species': 'porcine', 'base_weight': 220, 'weight_variance': 50},
    'cow': {'species': 'bovine', 'base_weight': 2800, 'weight_variance': 400},
    'bull': {'species': 'bovine', 'base_weight': 2900, 'weight_variance': 300},
    'ox': {'species': 'bovine', 'base_weight': 2850, 'weight_variance': 350},
    'sheep': {'species': 'ovine', 'base_weight': 180, 'weight_variance': 30},
    'goat': {'species': 'caprine', 'base_weight': 190, 'weight_variance': 35},
    'deer': {'species': 'cervine', 'base_weight': 250, 'weight_variance': 60}
}

def generate_animal_id():
    """Generate realistic UK animal ID"""
    prefix = "UK"
    id1 = random.randint(100000, 999999)
    id2 = random.randint(10000, 99999)
    return f"{prefix}-{id1}-{id2}"

def get_animal_weight(animal_type, base_weight=None):
    """Generate realistic weight for animal type"""
    if base_weight is None:
        base_weight = ANIMAL_TYPES[animal_type]['base_weight']
    variance = ANIMAL_TYPES[animal_type]['weight_variance']
    return round(base_weight + random.uniform(-variance, variance), 2)

def simulate_weight_change(current_weight, days_passed, animal_type):
    """Simulate realistic weight change over time"""
    # Daily weight change rate (can be positive or negative)
    if animal_type in ['pig', 'cow', 'bull', 'ox']:
        daily_rate = random.uniform(-0.002, 0.005)  # -0.2% to +0.5% per day
    else:
        daily_rate = random.uniform(-0.003, 0.004)  # Smaller animals more variable
    
    # Apply weight change
    weight_change = current_weight * daily_rate * days_passed
    new_weight = max(current_weight + weight_change, current_weight * 0.8)  # Don't lose more than 20%
    return round(new_weight, 2)

def get_price(animal_type, weight):
    """Generate realistic prices based on animal type and weight"""
    # Price per kg varies by animal type
    price_per_kg = {
        'pig': random.uniform(1.8, 2.2),
        'cow': random.uniform(3.2, 4.1),
        'bull': random.uniform(3.5, 4.4),
        'ox': random.uniform(3.3, 4.2),
        'sheep': random.uniform(4.1, 5.2),
        'goat': random.uniform(4.5, 5.8),
        'deer': random.uniform(6.2, 8.1)
    }
    
    base_price = weight * price_per_kg[animal_type]
    # Add some market variation
    variation = random.uniform(0.85, 1.15)
    return round(base_price * variation, 2)

def build_trading_networks():
    """Build realistic trading relationships based on CPH geography"""
    
    # Get farms, markets, and abattoirs
    farms = cph_df[cph_df['location_type'] == 'farm']['location_name'].unique()
    markets = cph_df[cph_df['location_type'] == 'market']['location_name'].unique()
    abattoirs = cph_df[cph_df['location_type'] == 'abattoir']['location_name'].unique()
    
    # Build trading preferences
    trading_relationships = {}
    
    for farm in farms:
        # Each farm prefers 1-2 markets (based on geography/tradition)
        preferred_markets = random.sample(list(markets), min(2, len(markets)))
        primary_market = preferred_markets[0]
        
        # 85-90% of sales go to primary market
        market_weights = {primary_market: random.uniform(0.85, 0.90)}
        if len(preferred_markets) > 1:
            market_weights[preferred_markets[1]] = 1.0 - market_weights[primary_market]
        
        trading_relationships[farm] = {
            'preferred_markets': market_weights,
            'preferred_abattoir': random.choice(abattoirs)
        }
    
    return trading_relationships

def generate_movement_chain(animal_id, animal_type, trading_relationships, num_movements=50):
    """Generate a realistic movement chain for an animal"""
    movements = []
    
    # Start at a random farm
    farms = list(trading_relationships.keys())
    current_location = random.choice(farms)
    current_date = datetime(2021, 1, 1) + timedelta(days=random.randint(0, 30))
    current_weight = get_animal_weight(animal_type)
    
    # Get CPH for starting location
    current_cph = cph_df[cph_df['location_name'] == current_location]['cph'].iloc[0]
    
    movement_id = 1
    
    for i in range(num_movements):
        # Determine next movement type and location
        location_type = cph_df[cph_df['location_name'] == current_location]['location_type'].iloc[0]
        
        if location_type == 'farm':
            # From farm: decide on sale (to market), grazing (to another field), or slaughter
            movement_type = random.choices(
                ['sale', 'grazing', 'slaughter'],
                weights=[0.7, 0.25, 0.05]  # 70% sale, 25% grazing, 5% direct slaughter
            )[0]
            
            if movement_type == 'sale':
                # Go to preferred market
                farm_prefs = trading_relationships[current_location]['preferred_markets']
                next_location = random.choices(
                    list(farm_prefs.keys()),
                    weights=list(farm_prefs.values())
                )[0]
                price = get_price(animal_type, current_weight)
                
            elif movement_type == 'grazing':
                # Move to another field (same farm or nearby farm)
                if random.random() < 0.7:  # 70% stay within same farm
                    same_farm_locations = cph_df[
                        (cph_df['location_name'].str.contains(current_location.split(' - ')[0])) &
                        (cph_df['location_name'] != current_location)
                    ]['location_name'].tolist()
                    
                    if same_farm_locations:
                        next_location = random.choice(same_farm_locations)
                    else:
                        next_location = random.choice(farms)
                else:
                    next_location = random.choice(farms)
                price = np.nan
                
            else:  # slaughter
                next_location = trading_relationships[current_location]['preferred_abattoir']
                price = get_price(animal_type, current_weight)
        
        elif location_type == 'market':
            # From market: usually purchase (to farm) or slaughter
            movement_type = random.choices(
                ['purchase', 'slaughter'],
                weights=[0.85, 0.15]  # 85% purchase, 15% slaughter
            )[0]
            
            if movement_type == 'purchase':
                next_location = random.choice(farms)
                price = get_price(animal_type, current_weight)
            else:
                abattoirs = cph_df[cph_df['location_type'] == 'abattoir']['location_name'].tolist()
                next_location = random.choice(abattoirs)
                price = get_price(animal_type, current_weight)
        
        else:  # abattoir
            # From abattoir: rare but could go to market (processed goods)
            if random.random() < 0.1:  # 10% chance
                markets = cph_df[cph_df['location_type'] == 'market']['location_name'].tolist()
                next_location = random.choice(markets)
                movement_type = 'sale'
                price = get_price(animal_type, current_weight) * 1.3  # Processed goods premium
            else:
                break  # End chain at abattoir
        
        # Get next CPH
        next_cph = cph_df[cph_df['location_name'] == next_location]['cph'].iloc[0]
        
        # Calculate movement date (1-30 days later)
        days_gap = random.randint(1, 30)
        next_date = current_date + timedelta(days=days_gap)
        
        # Update weight based on time passed
        next_weight = simulate_weight_change(current_weight, days_gap, animal_type)
        
        # Create movement record
        movement = {
            'movement_id': movement_id,
            'animal_id': animal_id,
            'animal_type': animal_type,
            'species': ANIMAL_TYPES[animal_type]['species'],
            'from_location': current_cph,
            'to_location': next_cph,
            'movement_date': next_date.strftime('%Y-%m-%d'),
            'weight': next_weight,
            'price': price if not pd.isna(price) else np.nan,
            'movement_type': movement_type
        }
        
        movements.append(movement)
        
        # Update for next iteration
        current_location = next_location
        current_cph = next_cph
        current_date = next_date
        current_weight = next_weight
        movement_id += 1
        
        # Break if we end at abattoir
        if cph_df[cph_df['location_name'] == current_location]['location_type'].iloc[0] == 'abattoir':
            break
    
    return movements

def generate_realistic_dataset(num_animals=200, movements_per_animal=50):
    """Generate the complete realistic dataset"""
    
    print("Building trading networks...")
    trading_relationships = build_trading_networks()
    
    print(f"Generating movements for {num_animals} animals...")
    all_movements = []
    
    for i in range(num_animals):
        if i % 50 == 0:
            print(f"  Generated {i}/{num_animals} animals...")
        
        # Choose random animal type
        animal_type = random.choice(list(ANIMAL_TYPES.keys()))
        animal_id = generate_animal_id()
        
        # Generate movement chain
        movements = generate_movement_chain(
            animal_id, animal_type, trading_relationships, movements_per_animal
        )
        
        all_movements.extend(movements)
    
    # Create DataFrame
    df = pd.DataFrame(all_movements)
    
    # Add location names and types
    df = df.merge(
        cph_df[['cph', 'location_name', 'location_type']], 
        left_on='from_location', right_on='cph', how='left'
    ).rename(columns={'location_name': 'from_name', 'location_type': 'from_type'})
    df.drop(columns=['cph'], inplace=True)
    
    df = df.merge(
        cph_df[['cph', 'location_name', 'location_type']], 
        left_on='to_location', right_on='cph', how='left'
    ).rename(columns={'location_name': 'to_name', 'location_type': 'to_type'})
    df.drop(columns=['cph'], inplace=True)
    
    # Remove any duplicate rows that may have been created
    df = df.drop_duplicates()
    df.reset_index(drop=True, inplace=True)
    
    return df

if __name__ == "__main__":
    # Generate realistic dataset
    df = generate_realistic_dataset(num_animals=200, movements_per_animal=50)
    
    # Save to CSV
    df.to_csv("data/realistic_movement_data.csv", index=False)
    
    print("=== REALISTIC MOVEMENT DATA GENERATED ===")
    print(f"Total movements: {len(df)}")
    print(f"Unique animals: {df['animal_id'].nunique()}")
    print(f"Average movements per animal: {len(df) / df['animal_id'].nunique():.1f}")
    
    print("\nAnimal type distribution:")
    for animal_type in df['animal_type'].value_counts().index:
        count = df['animal_type'].value_counts()[animal_type]
        animals = df[df['animal_type'] == animal_type]['animal_id'].nunique()
        print(f"  {animal_type}: {animals} animals, {count} movements")
    
    print("\nMovement type distribution:")
    movement_counts = df['movement_type'].value_counts()
    for movement_type, count in movement_counts.items():
        print(f"  {movement_type}: {count} ({count/len(df)*100:.1f}%)")
    
    print("\n✓ Saved to data/realistic_movement_data.csv")
