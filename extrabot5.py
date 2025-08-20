from flask import Flask, request, jsonify, render_template_string
from SPARQLWrapper import SPARQLWrapper, JSON
from rdflib import Graph, URIRef, Literal, Namespace
from rdflib.namespace import RDFS
import pandas as pd
import re, os, requests
from transformers import MT5Tokenizer, MT5ForConditionalGeneration
import torch
import ast
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
import torchaudio
import tempfile
from pydub import AudioSegment

# Load mT5 model
model_name = "google/mt5-small"
tokenizer = MT5Tokenizer.from_pretrained(model_name)
model = MT5ForConditionalGeneration.from_pretrained(model_name)

#Load IndicASRModel from local directory
from model_onnx import IndicASRModel
asr_model = IndicASRModel.from_pretrained("C:/Users/sriha/indic-conformer-600m-multilingual")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
asr_model = asr_model.to(device)

app = Flask(__name__)

# Constants
CSV_FILE = 'Tamil_dataset.csv'
TTL_FILE = 'tamil_data.ttl'
GRAPHDB_REPO = 'http://localhost:7200/repositories/tamil'
GRAPHDB_UPLOAD = 'http://localhost:7200/repositories/tamil/statements'
ENDPOINT = GRAPHDB_REPO
EX = Namespace("http://example.org/ayurveda#")
sparql = SPARQLWrapper(ENDPOINT)


# RDF conversion
def convert_csv_to_ttl():
    df = pd.read_csv(CSV_FILE)
    g = Graph()
    g.bind("ex", EX)
    g.bind("rdfs", RDFS)
    for _, row in df.iterrows():
        head = URIRef(EX + str(row['head']).strip().replace(" ", "_"))
        tail = URIRef(EX + str(row['tail']).strip().replace(" ", "_"))
        relation_uri = URIRef(EX + ''.join(w.capitalize() for w in row['relation'].strip().split()))
        g.add((head, relation_uri, tail))
        g.add((head, RDFS.label, Literal(str(row['head']), lang="ta")))
        g.add((tail, RDFS.label, Literal(str(row['tail']), lang="ta")))
    g.serialize(destination=TTL_FILE, format='turtle')
    return TTL_FILE

def upload_to_graphdb(ttl_file):
    headers = {'Content-Type': 'text/turtle'}
    with open(ttl_file, 'rb') as f:
        res = requests.post(GRAPHDB_UPLOAD, headers=headers, data=f)
    return res.status_code == 204

# SPARQL Template Generator Logic
def build_custom_template_map():
    def add(role, rel, direction, question, sparql_body):
        template_map[(role, rel)] = {
            "direction": direction,
            "question": question,
            "sparql": f"""PREFIX ex: <http://example.org/ayurveda#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?label WHERE {{
  {sparql_body.replace("?label", "?entity")}
  ?entity rdfs:label ?label .
  FILTER(lang(?label) = "ta")
}}"""
        }

    template_map = {}
  
    add("HERB", "treats", "forward", "What diseases are treated by EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:treats ?label .")
    add("DISEASE", "treats", "reverse", "Which herbs treat EXAMPLE_TERM?", "?label ex:treats ex:EXAMPLE_TERM .")
    add("COMBO", "contains", "forward", "What ingredients are in EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:contains ?label .")
    add("INGREDIENT", "contains", "reverse", "Which combos contain EXAMPLE_TERM?", "?label ex:contains ex:EXAMPLE_TERM .")
    add("SYMPTOM", "Symptom", "reverse", "Which diseases have the symptom EXAMPLE_TERM?", "?label ex:Symptom ex:EXAMPLE_TERM .")
    add("DISEASE", "Symptom", "forward", "What are the symptoms of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:Symptom ?label .")
    add("REQUIREMENT", "Requires", "reverse", "Which remedies require EXAMPLE_TERM?", "?label ex:Requires ex:EXAMPLE_TERM .")
    add("DISEASE", "Requires", "forward", "What are the requirements of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:Requires ?label .")
    add("HERB", "cures", "forward", "What diseases are cured by EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:cures ?label .")
    add("DISEASE", "cures", "reverse", "Which herbs cure EXAMPLE_TERM?", "?label ex:cures ex:EXAMPLE_TERM .")
    add("HERB", "used for", "forward", "What is EXAMPLE_TERM used for?", "ex:EXAMPLE_TERM ex:used for ?label .")
    add("PURPOSE", "used for", "reverse", "Which herbs are used for EXAMPLE_TERM?", "?label ex:used for ex:EXAMPLE_TERM .")
    add("REMEDY", "procedure", "forward", "What is the procedure of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:procedure ?label .")
    add("HERB", "health", "forward", "What are the health benefits of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:health ?label .")
    add("SYMPTOM", "reveals", "forward", "What does the symptom EXAMPLE_TERM reveal?", "ex:EXAMPLE_TERM ex:reveals ?label .")
    add("DISEASE", "has symptom", "forward", "What symptoms are associated with EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:has symptom ?label .")
    add("SYMPTOM", "has symptom", "reverse", "Which diseases have the symptom EXAMPLE_TERM?", "?label ex:has symptom ex:EXAMPLE_TERM .")
    add("CAUSE", "cause", "forward", "What does EXAMPLE_TERM cause?", "ex:EXAMPLE_TERM ex:cause ?label .")
    add("DISEASE", "controlled by", "forward", "How is EXAMPLE_TERM controlled?", "ex:EXAMPLE_TERM ex:controlled by ?label .")
    add("PERIOD", "charateristics", "forward", "What are the characteristics of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:charateristics ?label .")
    add("HERB", "taste", "forward", "What is the taste of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:taste ?label .")
    add("DISEASE", "causes", "forward", "What does EXAMPLE_TERM cause?", "ex:EXAMPLE_TERM ex:causes ?label .")
    add("CAUSE", "causes", "reverse", "Which diseases are caused by EXAMPLE_TERM?", "?label ex:causes ex:EXAMPLE_TERM .")
    add("HERB", "alias", "forward", "What are the aliases of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:alias ?label .")
    add("ALIAS", "alias", "reverse", "Which herbs are known as EXAMPLE_TERM?", "?label ex:alias ex:EXAMPLE_TERM .")
    add("DISEASE", "curedby", "forward", "What cures EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:curedby ?label .")
    add("HERB", "curedby", "reverse", "Which diseases are cured by EXAMPLE_TERM?", "?label ex:curedby ex:EXAMPLE_TERM .")
    add("DISEASE", "treatment procedure", "forward", "What is the treatment procedure for EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:treatment procedure ?label.")
    add("HERB", "helps", "forward", "What does EXAMPLE_TERM help with?", "ex:EXAMPLE_TERM ex:helps ?label .")
    add("CONDITION", "helps", "reverse", "Which herbs help with EXAMPLE_TERM?", "?label ex:helps ex:EXAMPLE_TERM .")
    add("HERB", "preserve", "forward", "What does EXAMPLE_TERM preserve?", "ex:EXAMPLE_TERM ex:preserve ?label .")
    add("HERB", "benefit", "forward", "What are the benefits of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:benefit ?label .")
    add("HERB", "relieves", "forward", "What does EXAMPLE_TERM relieve?", "ex:EXAMPLE_TERM ex:relieves ?label .")
    add("SYMPTOM", "relieves", "reverse", "Which herbs relieve EXAMPLE_TERM?", "?label ex:relieves ex:EXAMPLE_TERM .")
    add("HERB", "type", "forward", "What type is EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:type ?label .")
    add("CATEGORY", "type", "reverse", "Which herbs belong to EXAMPLE_TERM type?", "?label ex:type ex:EXAMPLE_TERM .")
    add("HERB", "uses", "forward", "What are the uses of EXAMPLE_TERM?", "ex:EXAMPLE_TERM ex:uses ?label .")
    add("USAGE", "uses", "reverse", "Which herbs are used for EXAMPLE_TERM?", "?label ex:uses ex:EXAMPLE_TERM .")



    return template_map


def generate_sparql_templates(template_map, output_file="SPARQL_Templates_Custom.txt"):
    entries = []
    example_word = "EXAMPLE_TERM"
    uri = f"ex:{example_word.replace(' ', '_')}"

    for (role, relation), template in template_map.items():
        sparql = template["sparql"].replace("EXAMPLE_TERM", uri).strip()
        question = template["question"].replace("EXAMPLE_TERM", example_word)

        block = f"# Role: {role.upper()} → {relation.upper()}\nSPARQL:\n{sparql}\n\nENGLISH QUESTION:\n{question}\n\n" + ("-"*60) + "\n"
        entries.append(block)

    with open(output_file, "w", encoding="utf-8") as f:
        f.writelines(entries)


# SPARQL pattern mappings
pattern_map = [
    (r"(.+?) என்னென்ன மூலிகைகள் கொண்டிருக்கின்றன", "Contains", "head", "What ingredients are in EXAMPLE_TERM?"),
    (r"(.+?) எதில் அடங்கியுள்ளது", "Contains", "tail", "Which combos contain EXAMPLE_TERM?"),
    (r"(.+?) எதை குணமாக்குகிறது", "Treats", "head", "What diseases are treated by EXAMPLE_TERM?"),
    (r"(.+?) குணமாக எதை பயன்படுத்தலாம்", "Treats", "tail", "Which herbs treat EXAMPLE_TERM?"),
    (r"(.+?) நோய்க்கான அறிகுறிகள் என்னென்ன", "Symptom", "head", "What are the symptoms of EXAMPLE_TERM?"),
    (r"(.+?) என்பதற்கான நோய்கள் என்னென்ன", "Symptom", "tail", "Which diseases have the symptom EXAMPLE_TERM?"),
    (r"(.+?) குணமாக என்னென்ன மூலிகைகள் தேவை", "Requires", "head", "What are the requirements of EXAMPLE_TERM?"),
    (r"(.+?) கொண்ட தயாரிப்புகள் என்னென்ன", "Requires", "tail", "Which remedies require EXAMPLE_TERM?"),
    (r"(.+?) எந்த நோய்களை குணமாக்குகிறது", "Cures", "head", "What diseases are cured by EXAMPLE_TERM?"),
    (r"(.+?)குணமாக்க எந்த மூலிகைகள் பயன்படுத்தப்படுகின்றன", "Cures", "tail", "Which herbs cure EXAMPLE_TERM?"),
    (r"(.+?) எந்த நோயை ஏற்படுத்துகிறது", "Causes", "head", "What does EXAMPLE_TERM cause?"),
    (r"(.+?) ஏற்பட காரணமாக என்ன இருக்கிறது", "Causes", "tail", "Which diseases are caused by EXAMPLE_TERM?"),
    (r"(.+?) என்பதற்கான மற்றொரு பெயர் என்ன", "Alias", "head", "What are the aliases of EXAMPLE_TERM?"),
    (r"(.+?) யாரால் அல்லது எதனால் குறிப்பிடப்படுகிறது", "Alias", "tail", "Which herbs are known as EXAMPLE_TERM?"),
    (r"(.+?) எந்த மூலிகையால் குணமாகிறது", "Curedby", "head", "What cures EXAMPLE_TERM?"),
    (r"(.+?) எந்த நோயை குணமாக்க பயன்படுகிறது", "Curedby", "tail", "Which diseases are cured by EXAMPLE_TERM?"),
    (r"(.+?) உடல்நலத்திற்குத் தரும் பயன்கள் என்ன", "Health", "head", "What are the health benefits of EXAMPLE_TERM?"),
    (r"(.+?) உடல்நலத்தை மேம்படுத்த என்ன பயன்படுத்தலாம்", "Health", "tail", "What helps improve health via EXAMPLE_TERM?"),
    (r"(.+?) மூலம் செய்யவேண்டிய சிகிச்சை முறை என்ன", "TreatmentProcedure", "head", "What is the treatment procedure for EXAMPLE_TERM?"),
    (r"(.+?) சிகிச்சைக்கு பயன்படுத்தப்படும் செய்முறை என்ன", "TreatmentProcedure", "tail", "What is the treatment procedure for EXAMPLE_TERM?"),
    (r"(.+?) என்னென்ன அறிகுறிகளை காட்டுகிறது", "HasSymptom", "head", "What symptoms are associated with EXAMPLE_TERM?"),
    (r"(.+?) என்பது எந்த நோயின் அறிகுறியாக இருக்கலாம்", "HasSymptom", "tail", "Which diseases have the symptom EXAMPLE_TERM?"),
    (r"(.+?) ஏற்பட காரணம் என்ன", "Cause", "head", "What does EXAMPLE_TERM cause?"),
    (r"(.+?) எந்த நோயை ஏற்படுத்துகிறது", "Cause", "tail", "Which diseases are caused by EXAMPLE_TERM?"),
    (r"(.+?) எதற்கு உதவுகிறது", "Helps", "head", "What does EXAMPLE_TERM help with?"),
    (r"(.+?) உதவ எது பயன்படுகிறது", "Helps", "tail", "Which herbs help with EXAMPLE_TERM?"),
    (r"(.+?) பாதுகாக்க என்ன பயன்படுத்தப்படுகிறது", "Preserve", "head", "What does EXAMPLE_TERM preserve?"),
    (r"(.+?) மூலம் எது பாதுகாக்கப்படுகிறது", "Preserve", "tail", "What is preserved using EXAMPLE_TERM?"),
    (r"(.+?) மூலம் பெறும் நன்மைகள் என்ன", "Benefit", "head", "What are the benefits of EXAMPLE_TERM?"),
    (r"(.+?) செய்ய என்ன பயன்படுத்தலாம்", "Benefit", "tail", "What helps to obtain EXAMPLE_TERM?"),
    (r"(.+?) எந்த பிரச்சனையை ஒதுக்க உதவுகிறது", "Relieves", "head", "What does EXAMPLE_TERM relieve?"),
    (r"(.+?) ஒதுக்க எது பயன்படுகிறது", "Relieves", "tail", "Which herbs relieve EXAMPLE_TERM?"),
    (r"(.+?) எதற்காக பயன்படுத்தப்படுகிறது", "UsedFor", "head", "What is EXAMPLE_TERM used for?"),
    (r"(.+?) பயன்படுத்த எது பயன்படுகிறது", "UsedFor", "tail", "Which herbs are used for EXAMPLE_TERM?"),
    (r"(.+?) செய்ய எது வழிமுறை ஆகும்", "Procedure", "tail", "What method is used for EXAMPLE_TERM?"),
    (r"(.+?) எந்த வகையை சேர்ந்தது", "Type", "head", "What type is EXAMPLE_TERM?"),
    (r"(.+?) வகையைச் சேர்ந்தவை என்னென்ன", "Type", "tail", "Which herbs belong to EXAMPLE_TERM type?"),
    (r"(.+?)எதனால் கட்டுப்படுகிறது", "ControlledBy", "head", "How is EXAMPLE_TERM controlled?"),
    (r"(.+?) கட்டுப்படுத்த என்ன செய்கிறார்கள்", "ControlledBy", "tail", "What controls EXAMPLE_TERM?"),
    (r"(.+?) மூலம் எது தெரியவருகிறது", "Reveals", "head", "What does the symptom EXAMPLE_TERM reveal?"),
    (r"(.+?) தெரிய எது காரணம்", "Reveals", "tail", "What reveals EXAMPLE_TERM?"),
    (r"(.+?) உடைய சுவை என்ன", "Taste", "head", "What is the taste of EXAMPLE_TERM?"),
    (r"(.+?) சுவையுடைய மூலிகைகள் என்ன", "Taste", "tail", "Which herbs have taste EXAMPLE_TERM?"),
    (r"(.+?) எப்படி பயன்படுத்தப்படுகிறது", "Uses", "head", "What are the uses of EXAMPLE_TERM?"),
    (r"(.+?) பயன்படுத்த எது உதவுகிறது", "Uses", "tail", "Which herbs are used for EXAMPLE_TERM?")

]

def generate_sparql(predicate, entity, direction):
    if direction == "head":
        return f"""PREFIX ex: <http://example.org/ayurveda#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?label WHERE {{
  ex:{entity.replace(" ", "_")} ex:{predicate} ?entity .
  ?entity rdfs:label ?label .
  FILTER(lang(?label) = "ta")
}}"""
    else:
        return f"""PREFIX ex: <http://example.org/ayurveda#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?label WHERE {{
  ?entity ex:{predicate} ex:{entity.replace(" ", "_")} .
  ?entity rdfs:label ?label .
  FILTER(lang(?label) = "ta")
}}"""
        
@app.route("/")
def index():
   return render_template_string("""
<!DOCTYPE html>
<html lang="ta"> 
<head>
  <meta charset="UTF-8">
  <title>Tamil Ayurveda Bot</title>

  
  <link href="https://fonts.googleapis.com/css2?family=Noto+Serif+Tamil&display=swap" rel="stylesheet">

  <style>
    /* Basic body styling */
    body {
      margin: 0;
      font-family: 'Segoe UI', sans-serif;
      background: url('https://www.transparenttextures.com/patterns/cream-dust.png'), linear-gradient(to right, #fbe9e7, #fffde7);
      background-blend-mode: multiply;
      background-repeat: repeat;
      background-size: auto;
      display: flex;
      justify-content: center;
      align-items: center;
      height: 100vh;
    }

    /* Chat container box styling */
    .chat-container {
      background: #fffefb;
      width: 100%;
      max-width: 400px;
      height: 90vh;
      border-radius: 24px;
      box-shadow: 0 8px 40px rgba(0, 0, 0, 0.25);
      display: flex;
      flex-direction: column;
      overflow: hidden;
      border: 4px double #8d6e63;
    }

    /* Chat header banner */
    .chat-header {
      background: linear-gradient(to right, #7b1fa2, #ec407a);
      color: white;
      padding: 20px;
      text-align: center;
      font-size: 22px;
      font-weight: bold;
      letter-spacing: 1px;
    }

    /* Scrollable message area */
    .chat-box {
      flex-grow: 1;
      overflow-y: auto;
      padding: 16px;
      background: url('https://www.transparenttextures.com/patterns/paper-fibers.png');
      font-family: 'Noto Serif Tamil', serif;
    }

    /* Message bubble containers */
    .chat-msg {
      margin: 12px 0;
      display: flex;
    }

    .chat-msg.user {
      justify-content: flex-end; /* Align user messages to the right */
    }

    .chat-msg.bot {
      justify-content: flex-start; /* Align bot messages to the left */
    }

    /* Styling for message bubbles */
    .chat-msg span {
      max-width: 80%;
      padding: 12px 16px;
      border-radius: 20px;
      font-size: 16px;
      line-height: 1.6;
      display: inline-block;
      word-wrap: break-word;
      box-shadow: 1px 1px 8px rgba(0,0,0,0.05);
    }

    .chat-msg.user span {
      background: #64b5f6;
      color: #fff;
    }

    .chat-msg.bot span {
      background: #f8bbd0;
      color: #3e2723;
    }

    /* Input area at bottom */
    .input-area {
      display: flex;
      border-top: 2px solid #f1f1f1;
      padding: 14px;
      background: #fefae0;
      align-items: center;
    }

    .input-area input {
      flex-grow: 1;
      padding: 12px;
      font-size: 16px;
      border-radius: 12px;
      border: 1px solid #bbb;
      outline: none;
    }

    .input-area button {
      background: linear-gradient(to right, #ab47bc, #ec407a);
      color: white;
      border: none;
      padding: 10px 16px;
      margin-left: 8px;
      font-size: 16px;
      border-radius: 12px;
      cursor: pointer;
      transition: background 0.3s ease;
    }

    .input-area button:hover {
      background: linear-gradient(to right, #8e24aa, #d81b60);
    }

    /* Microphone listening indicator animation */
    .listening {
      animation: pulse 1s infinite;
      font-weight: bold;
      color: #d50000;
      margin-left: 10px;
    }

    @keyframes pulse {
      0% { opacity: 1; }
      50% { opacity: 0.5; }
      100% { opacity: 1; }
    }
  </style>
</head>

<body>
  <!-- Main chat UI -->
  <div class="chat-container">
    <div class="chat-header">🌿 Tamil Herbal Wisdom Assistant</div>

    <!-- Messages will appear here -->
    <div class="chat-box" id="chatbox">
      <div class="chat-msg bot"><span>வணக்கம்! 🤖 `/start` எனத் type செய்யவும் அல்லது 🎤 சின்னத்தை அழுத்தி தமிழில் பேசவும்.</span></div>
    </div>

    <!-- Input area for user text or voice -->
    <div class="input-area">
      <input type="text" id="userInput" placeholder="Type or speak your Tamil question..." />
      <button onclick="sendMessage()">Send</button>  <!-- Manual text submission -->
      <button onclick="startListening()">Speak</button>  <!-- Starts voice input -->
      <div id="listeningStatus" class="listening" style="display:none;">🎙️ கேட்கிறது...</div>
    </div>
  </div>

  <script>
    // Function to display messages in chat window
    function appendMessage(sender, text) {
      const box = document.getElementById('chatbox');
      const msg = document.createElement('div');
      msg.className = 'chat-msg ' + sender;
      msg.innerHTML = '<span>' + text + '</span>';
      box.appendChild(msg);
      box.scrollTop = box.scrollHeight; // Auto scroll to latest message
    }

    // Handles sending user message (text) to backend
    function sendMessage() {
      const input = document.getElementById('userInput');
      const message = input.value.trim();
      if (!message) return;

      appendMessage('user', message);  // Show user message
      input.value = '';  // Clear input box

      // Handle special /start command
      if (message === "/start") {
        setTimeout(() => {
          appendMessage('bot', "நீங்கள் தேவையான மூலிகை, நோய் அல்லது அறிகுறியை தமிழில் கேட்கலாம்.");
        }, 500);
        return;
      }

      // Send user message to /predict API
      fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: message })
      })
      .then(res => res.json())
      .then(data => {
        // Show bot's response
        if (data.blocks.length === 0) {
          appendMessage('bot', "மன்னிக்கவும்! பொருத்தமான தகவல் இல்லை.");
        } else {
          for (const block of data.blocks) {
            let response = `📌 ${block.sentence}`;
            appendMessage('bot', response);
          }
        }
      })
      .catch(err => {
        appendMessage('bot', "பிழை ஏற்பட்டது. மீண்டும் முயற்சிக்கவும்.");
      });
    }

    // ---------- AUDIO RECORDING SECTION BELOW ----------

    let mediaRecorder;
    let audioChunks = [];

    // Handles audio recording from mic
    function startListening() {
      const status = document.getElementById("listeningStatus");
      status.style.display = "inline"; // Show 🎙️ indicator
      audioChunks = [];

      // Request access to user's microphone
      navigator.mediaDevices.getUserMedia({ audio: true })
        .then(stream => {
          mediaRecorder = new MediaRecorder(stream);
          mediaRecorder.start();  // Begin recording

          // Collect audio data chunks
          mediaRecorder.ondataavailable = event => {
            audioChunks.push(event.data);
          };

          // On stop, send audio to backend
          mediaRecorder.onstop = () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/wav' }); // Combine chunks
            const formData = new FormData();
            formData.append('audio', audioBlob, 'recording.wav');

            // Send recorded audio to Flask backend
            fetch('/whisper', {
              method: 'POST',
              body: formData
            })
            .then(response => response.json())
            .then(data => {
              status.style.display = "none"; // Hide 🎙️ status
              if (data.transcription) {
                document.getElementById('userInput').value = data.transcription; // Fill input
                sendMessage();  // Automatically trigger send
              } else {
                appendMessage('bot', "🎤 உரையை எடுக்க முடியவில்லை. மீண்டும் முயற்சிக்கவும்.");
              }
            })
            .catch(err => {
              status.style.display = "none";
              appendMessage('bot', "🎤 பிழை ஏற்பட்டது.");
            });
          };

          // Stop recording after 10 seconds
          setTimeout(() => {
            mediaRecorder.stop();
          }, 10000); // You can adjust this duration
        })
        .catch(error => {
          status.style.display = "none";
          appendMessage('bot', "🎤 மைக் அனுமதி இல்லை.");
        });
    }
  </script>
</body>
</html>
""")

# Load prompt templates from external file
template_file_path = r"C:\Users\sriha\prompt_templates.txt"  
with open(template_file_path, "r", encoding="utf-8") as f:
    prompt_templates = ast.literal_eval("{" + f.read().strip().rstrip(",") + "}")


@app.route("/predict", methods=["POST"])
def predict():
    user_input = request.json["query"].strip()
    blocks = []

    for pattern, predicate, direction, question in pattern_map:
        match = re.match(pattern, user_input)
        if match:
            entity = match.group(1).strip()
            sparql_query = generate_sparql(predicate, entity, direction)
            sparql.setQuery(sparql_query)
            sparql.setReturnFormat(JSON)
            results = sparql.query().convert()

            values = [b['label']['value'] for b in results['results']['bindings']]
            unique_values = list(dict.fromkeys(values))

            # Get the appropriate template
            template = prompt_templates.get(predicate, {}).get(direction)

            if template:
                # Prepare prompt using template
                prompt_text = template.format(entity=entity, values=", ".join(unique_values))

                # Model logic 
                inputs = tokenizer(prompt_text, return_tensors="pt", max_length=64, truncation=True)
                outputs = model.generate(**inputs, max_length=64, num_beams=4, early_stopping=True)
                sentence = tokenizer.decode(outputs[0], skip_special_tokens=True)
                sentence = prompt_text
            else:
                sentence = "மன்னிக்கவும், உரை உருவாக்க டெம்ப்ளேட் இல்லை."

            blocks.append({
                "question": question.replace("EXAMPLE_TERM", entity),
                "sparql": sparql_query,
                "values": unique_values,
                "sentence": sentence
            })

    return jsonify({"word": user_input, "blocks": blocks})

@app.route("/whisper", methods=["POST"])
def whisper_transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    audio_file = request.files["audio"]
    try:
        # Save uploaded (likely WebM or Opus) file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as raw_temp:
            audio_file.save(raw_temp.name)

        # Convert to proper WAV using pydub
        sound = AudioSegment.from_file(raw_temp.name)  # auto-detects format
        clean_wav_path = raw_temp.name + "_converted.wav"
        sound.export(clean_wav_path, format="wav")

        # Load clean WAV with torchaudio
        waveform, sr = torchaudio.load(clean_wav_path)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)

        # Transcribe using your model
        transcription = asr_model(waveform.squeeze(0), lang="ta", decoding="ctc")
        return jsonify({"transcription": transcription})

    except Exception as e:
        print("Error in /whisper:", str(e))
        return jsonify({"error": f"Transcription failed: {str(e)}"}), 500
if not os.path.exists(TTL_FILE):
    print(" Converting CSV to RDF...")
    ttl_file = convert_csv_to_ttl()
    uploaded = upload_to_graphdb(ttl_file)
    print("RDF uploaded to GraphDB." if uploaded else "Upload failed.")

# Always regenerate SPARQL template file 
print("Generating SPARQL_Templates_Custom.txt....")
custom_template_map = build_custom_template_map()
generate_sparql_templates(custom_template_map)
print("SPARQL_Templates_Custom.txt generated successfully.")


if __name__ == "__main__":
    app.run(debug=True)
