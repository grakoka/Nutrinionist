import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import jaccard_score

class RecipeProcessor:
    def __init__(self):
        self.model = joblib.load("best_classification_model.pkl")
        self.similar_recipes = pd.read_csv("data/similar_recipes.csv")

    def predict_rating(self, ingredient_vector):
        ingredient_vector = np.array(ingredient_vector).reshape(1, -1)
        
        predicted_class = self.model.predict(ingredient_vector)[0]
        
        if predicted_class == 0:
            return "bad"
        elif predicted_class == 1:
            return "so-so"
        else:
            return "great"  

    def get_nutrition(self, ingredient):
        nutrition_data = pd.read_csv("data/nutrition_facts.csv", index_col=0)  
        if ingredient in nutrition_data.index:
            return nutrition_data.loc[ingredient]
        return None

    def find_similar_recipes(self, recipe_vector, recipe_data, title_column):
    

        similarity = []
        for _, row in recipe_data.iterrows():
            similarity.append(jaccard_score(recipe_vector, row.values, average='binary'))
        df = recipe_data.copy()
        df["similarity"] = similarity

        top_recipes = df.sort_values(by='similarity', ascending=False).head(3)
        return self.similar_recipes[self.similar_recipes["title"].isin(title_column[top_recipes.index])]

