"""Generate mock order data with strong product affinity patterns.

Run this to create orders.json:
    python mock_data/generate_orders.py

The generated data has deliberate correlations so Apriori finds clear rules:
- Bread + Peanut Butter + Jelly (strongest)
- Milk + Cereal + Banana
- Chips + Salsa + Guacamole
- Spaghetti + Marinara + Parmesan
- Eggs + Butter + Bread (breakfast)
"""

import json
import random
from pathlib import Path

random.seed(42)

# Product names (must match products.json)
PRODUCTS = {
    1: "Whole Wheat Bread", 2: "White Bread", 3: "Multigrain Bread",
    4: "Creamy Peanut Butter", 5: "Crunchy Peanut Butter", 6: "Strawberry Jelly",
    7: "Whole Milk", 8: "2% Reduced Fat Milk", 9: "Honey Nut Cheerios",
    10: "Frosted Flakes", 11: "Banana", 12: "Organic Strawberries",
    13: "Avocado", 14: "Baby Spinach", 15: "Large Brown Eggs",
    16: "Unsalted Butter", 17: "Salted Butter", 18: "Tortilla Chips",
    19: "Salsa", 20: "Guacamole", 21: "Orange Juice",
    22: "Sparkling Water", 23: "Coffee Beans", 24: "Spaghetti",
    25: "Marinara Sauce", 26: "Parmesan Cheese", 27: "Potato Chips",
    28: "French Onion Dip", 29: "Ground Beef", 30: "Chicken Breast",
}

# Affinity groups with probability of including each item
AFFINITY_GROUPS = [
    # (products, base_probability, group_weight)
    ([1, 4, 6], 0.85, 25),      # bread + PB + jelly (STRONGEST)
    ([2, 5, 6], 0.80, 15),      # white bread + crunchy PB + jelly
    ([7, 9, 11], 0.80, 20),     # milk + cereal + banana
    ([8, 10, 11], 0.75, 15),    # 2% milk + cereal + banana
    ([18, 19, 20], 0.82, 18),   # chips + salsa + guacamole
    ([24, 25, 26], 0.83, 17),   # spaghetti + sauce + parmesan
    ([15, 16, 1], 0.78, 14),    # eggs + butter + bread (breakfast)
    ([27, 28, 22], 0.76, 12),   # potato chips + dip + sparkling water
    ([11, 12, 13], 0.72, 10),   # banana + strawberry + avocado
    ([29, 25, 26], 0.74, 11),   # ground beef + sauce + parmesan
    ([30, 14, 13], 0.70, 9),    # chicken + spinach + avocado
    ([21, 11, 12], 0.68, 8),    # OJ + banana + strawberry
    ([15, 17, 3], 0.72, 7),     # eggs + salted butter + multigrain bread
    ([23, 7, 9], 0.65, 6),      # coffee + milk + cereal
]

NUM_ORDERS = 5000


def generate_orders():
    orders = []
    order_id = 1

    # Build weighted group selection
    weights = [g[2] for g in AFFINITY_GROUPS]
    total_weight = sum(weights)
    probabilities = [w / total_weight for w in weights]

    for _ in range(NUM_ORDERS):
        user_id = random.randint(1, 2000)
        order_dow = random.randint(0, 6)
        order_hour = random.randint(6, 21)

        # Pick 1-3 affinity groups for this basket
        num_groups = random.choices([1, 2, 3], weights=[0.4, 0.4, 0.2])[0]
        chosen_indices = random.choices(
            range(len(AFFINITY_GROUPS)), weights=probabilities, k=num_groups
        )

        basket_products = set()
        for idx in chosen_indices:
            group_products, prob, _ = AFFINITY_GROUPS[idx]
            for pid in group_products:
                if random.random() < prob:
                    basket_products.add(pid)

        # Add 0-3 random products
        num_random = random.choices([0, 1, 2, 3], weights=[0.3, 0.35, 0.25, 0.1])[0]
        for _ in range(num_random):
            basket_products.add(random.randint(1, 30))

        # Skip if basket is too small
        if len(basket_products) < 2:
            continue

        for pid in sorted(basket_products):
            orders.append({
                "order_id": order_id,
                "user_id": user_id,
                "product_id": pid,
                "product_name": PRODUCTS[pid],
                "department": _get_dept(pid),
                "aisle": _get_aisle(pid),
                "order_dow": order_dow,
                "order_hour_of_day": order_hour,
                "reordered": 1 if random.random() < 0.4 else 0,
            })

        order_id += 1

    return orders


def _get_dept(pid):
    depts = {
        1: "bakery", 2: "bakery", 3: "bakery",
        4: "pantry", 5: "pantry", 6: "pantry",
        7: "dairy eggs", 8: "dairy eggs", 9: "breakfast",
        10: "breakfast", 11: "produce", 12: "produce",
        13: "produce", 14: "produce", 15: "dairy eggs",
        16: "dairy eggs", 17: "dairy eggs", 18: "snacks",
        19: "pantry", 20: "produce", 21: "beverages",
        22: "beverages", 23: "beverages", 24: "dry goods pasta",
        25: "pantry", 26: "dairy eggs", 27: "snacks",
        28: "dairy eggs", 29: "meat seafood", 30: "meat seafood",
    }
    return depts.get(pid, "other")


def _get_aisle(pid):
    aisles = {
        1: "bread", 2: "bread", 3: "bread",
        4: "peanut butter jelly", 5: "peanut butter jelly", 6: "peanut butter jelly",
        7: "milk", 8: "milk", 9: "cereals", 10: "cereals",
        11: "fresh fruits", 12: "fresh fruits", 13: "fresh fruits",
        14: "fresh vegetables", 15: "eggs", 16: "butter", 17: "butter",
        18: "chips pretzels", 19: "pasta sauce", 20: "fresh fruits",
        21: "juice", 22: "water", 23: "coffee",
        24: "pasta", 25: "pasta sauce", 26: "specialty cheeses",
        27: "chips pretzels", 28: "refrigerated",
        29: "packaged meat", 30: "packaged meat",
    }
    return aisles.get(pid, "other")


if __name__ == "__main__":
    orders = generate_orders()
    output_path = Path(__file__).parent / "orders.json"
    with open(output_path, "w") as f:
        json.dump(orders, f, indent=None)  # Compact format

    # Print stats
    order_ids = set(r["order_id"] for r in orders)
    print(f"Generated {len(orders)} line items across {len(order_ids)} orders")
    print(f"Written to {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.0f} KB")
