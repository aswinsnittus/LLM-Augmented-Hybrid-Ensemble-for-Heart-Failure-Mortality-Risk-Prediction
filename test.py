import google.generativeai as genai

genai.configure(api_key="AIzaSyC1rxkDvfHAFQjFP1H6YjjFPB49Dt23nVY")

model = genai.GenerativeModel("gemini-2.5-flash-lite")

response = model.generate_content("Say hello")

print(response.text)