from flask import Flask, request, jsonify
from recommender import recommend_item
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

def is_food_related(query: str) -> bool:
    """Detect whether the query is related to food or eating."""
    keywords = ["food", "eat", "meal", "dish", "snack", "recommend", "calorie",
                "breakfast", "lunch", "dinner", "hungry", "protein", "carbs"]
    
    query_lower = query.lower()
    return any(k in query_lower for k in keywords)


def build_humanlike_response(query, item_name, item_data):
    """Generate a natural, human-like, witty response."""
    
    # Out-of-context check
    if not is_food_related(query):
        return (
            f"Hmm, I’m not sure how that relates to food. "
            f"But hey, I *am* your food guide for the day 🍴 — "
            f"try asking me what you’d like to eat!"
        )

    # Base sentence
    response = f"Alright, based on what you said, I'd suggest {item_name}."

    # Add nutritional info only if requested
    q = query.lower()
    details_added = []

    if "calorie" in q or "calories" in q:
        details_added.append(f"it has around {item_data['Calories']} calories")
    if "carb" in q or "carbs" in q:
        details_added.append(f"{item_data['Total Carb (g)']}g of carbs")
    if "sodium" in q:
        details_added.append(f"{item_data['Sodium (mg)']}mg of sodium")

    if details_added:
        response += " For your info, " + ", ".join(details_added) + "."

    # Friendly ending
    response += " Want another recommendation?"

    return response


@app.post("/recommend")
def rec_api():
    data = request.json
    query = data.get("query", "")

    item_name, item_data = recommend_item(query)

    reply = build_humanlike_response(query, item_name, item_data)

    return jsonify({
        "recommendation": item_name,
        "details": item_data,
        "response": reply
    })


if __name__ == "__main__":
    app.run(port=5000)
