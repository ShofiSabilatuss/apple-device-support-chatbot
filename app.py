from flask import Flask, render_template, request, session
from model import chatbot_response

app = Flask(__name__)
app.secret_key = "uas_machine_learning_chatbot"


@app.route("/", methods=["GET", "POST"])
def index():

    # 1️⃣ INISIALISASI CHAT HISTORY (WAJIB)
    if "chat_history" not in session:
        session["chat_history"] = []

    # 2️⃣ RESET CHAT (GET)
    if request.args.get("reset") == "true":
        session["chat_history"] = []

    # 3️⃣ KIRIM PERTANYAAN (POST)
    if request.method == "POST" and request.form.get("question"):
        user_question = request.form.get("question")
        bot_response = chatbot_response(user_question)

        session["chat_history"].append({
            "user": user_question,
            "bot": bot_response
        })

        # Penting agar Flask tahu session berubah
        session.modified = True

    # 4️⃣ KIRIM CHAT HISTORY KE TEMPLATE
    return render_template(
        "index.html",
        chat_history=session["chat_history"]
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
