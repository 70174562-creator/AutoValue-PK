import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class AutoValueRAGChatbot:
    def __init__(self, kb_path="knowledge_base/pak_cars_kb.json", csv_path="dataset/pakwheels_used_cars.csv"):
        with open(kb_path, "r", encoding="utf-8") as f:
            self.kb = json.load(f)
        self.df = pd.read_csv(csv_path)

        # Build Retrieval Index (TF-IDF)
        self.corpus = [f"{item['topic']} {' '.join(item['keywords'])} {item['content']}" for item in self.kb]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.kb_vectors = self.vectorizer.fit_transform(self.corpus)

    def retrieve_knowledge(self, query):
        """Greedy Best-First Retrieval based on highest cosine similarity heuristic"""
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.kb_vectors).flatten()
        best_idx = scores.argmax()
        best_score = scores[best_idx]
        if best_score > 0.08:
            return self.kb[best_idx]["content"], self.kb[best_idx]["topic"], round(float(best_score), 2)
        return None, None, 0.0

    def retrieve_dataset_stats(self, query):
        """Retrieves live average price & mileage from dataset for mentioned car model"""
        q_lower = query.lower()
        car_keywords = {
            "alto": "Suzuki Alto",
            "wagon": "Suzuki Wagon R",
            "cultus": "Suzuki Cultus",
            "gli": "Toyota Corolla GLi",
            "altis": "Toyota Corolla Altis",
            "corolla": "Toyota Corolla",
            "city": "Honda City",
            "civic": "Honda Civic",
            "sportage": "Kia Sportage",
            "fortuner": "Toyota Fortuner"
        }
        for key, model_name in car_keywords.items():
            if key in q_lower:
                subset = self.df[self.df["car_model"].str.contains(model_name, case=False)]
                if not subset.empty:
                    avg_price = round(subset["fair_price_lakhs"].mean(), 2)
                    min_price = round(subset["fair_price_lakhs"].min(), 2)
                    max_price = round(subset["fair_price_lakhs"].max(), 2)
                    avg_km = int(subset["mileage"].mean())
                    return (
                        f"Dataset Insights ({model_name}): Average Fair Price = {avg_price} Lakhs PKR "
                        f"(Range: {min_price} - {max_price} Lakhs), Average Mileage = {avg_km:,} km."
                    )
        return None

    def generate_response(self, user_message, last_prediction=None):
        msg = user_message.strip()
        if not msg:
            return "Kripya apna sawal likhein! Main Pakistani used cars ki price, deal evaluation aur AI models ke baare mein madad kar sakta hoon."

        # Check if user asks about their current prediction on the website
        if last_prediction and any(w in msg.lower() for w in ["my car", "this car", "this deal", "result", "prediction", "evaluate", "meri gari"]):
            return (
                f"[Linked Website Context] Aap ne abhi {last_prediction['year']} {last_prediction['car_model']} "
                f"({last_prediction['mileage']} km) check ki hai. Hamare DNN model ke mutabiq is ki Fair Price "
                f"**{last_prediction['dnn_price']} Lakhs PKR** hai, jabke seller ki Asking Price "
                f"**{last_prediction['asking_price']} Lakhs** hai. SVM & Decision Tree ke mutabiq yeh **{last_prediction['deal_status']}** hai "
                f"aur yeh **{last_prediction['segment']}** mein aati hai."
            )

        kb_text, topic, score = self.retrieve_knowledge(msg)
        data_stats = self.retrieve_dataset_stats(msg)

        response_parts = []
        if data_stats:
            response_parts.append(f"📊 **Market Data:** {data_stats}")
        if kb_text:
            response_parts.append(f"📚 **Retrieved Knowledge ({topic}):** {kb_text}")

        if response_parts:
            return "\n\n".join(response_parts)

        return (
            "Main AutoValue PK RAG Assistant hoon! Aap mujh se yeh sawal pooch sakte hain:\n"
            "• 'Honda Civic ya Toyota Corolla ki average price kya hai?'\n"
            "• 'Used car kharidte waqt kya check karein?'\n"
            "• 'Meri select ki hui car ki deal kaisi hai?'\n"
            "• 'Is project mein kaun se AI algorithms use hue hain?'"
        )