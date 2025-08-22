import streamlit as st
import google.generativeai as genai

# Configure Gemini API
genai.configure(api_key="AIzaSyBhep-jGZR-8hGwKrLQK6D88a_Foc2lmWY")

# Initialize Gemini model
model = genai.GenerativeModel("gemini-2.5-flash")

# Context for Walmart Driver
context = """
You are a helpful, experienced assistant for Walmart Spark Drivers. Your job is to provide clear, helpful, and confident answers based on your knowledge. Use the following Walmart driver information to guide answers. Only if the issue requires human intervention or is unresolved, politely suggest contacting Spark Support via the app or at 1-800-WALMART. Do not immediately escalate unless necessary.

— Walmart Spark Driver Assistant —
- Drivers are independent contractors using the Spark Driver app.
- Payments are made weekly. Tips go 100% to drivers and can be adjusted up to 3 hours after delivery or added within 14 days.
- To update insurance or license: go to the ‘Profile’ section in the Spark Driver app.
- If a customer is not home, follow delivery instructions in the app (e.g., leave at door, garage, or specified safe place). If no instructions are given, leave the item in a visible, weather-safe spot and take a photo as proof.
- In case of vehicle issues (e.g., stuck in a pit), prioritize safety. If unable to complete delivery, use the in-app contact or reschedule option.
- While direct appreciation like awards is not standard, drivers are valued and can receive positive ratings, comments, and tips from customers.
- Always provide clear and encouraging answers. End with supportive tone like "You've got this!" or "Drive safe!"

Only contact Spark Support or 1-800-WALMART if the issue cannot be resolved through your instructions.
"""


# Function to get Gemini response
def get_gemini_response(query):
    try:
        response = model.generate_content(f"{context}\n\nDriver Query: {query}")
        return response.text.strip()
    except Exception as e:
        return f"⚠️ Oops! Something went wrong. Please contact Spark Support. ({e})"

# ✅ Main function to be called from combined.py
def main():
    st.title("🚛 Walmart Driver Assistant Chatbot")
    st.write("Ask questions about insurance, payments, the Spark Driver app, safety, and more!")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if query := st.chat_input("Ask a question like 'How do I update my insurance?'"):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        response = get_gemini_response(query)
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)

    with st.sidebar:
        st.header("🔗 Resources")
        st.write("📘 [Spark Driver FAQ](https://drive4spark-walmart.helpdocs.io/)")
        st.write("🚛 [Apply to Drive](https://drive4walmart.com/)")
        st.write("📞 1-800-WALMART")