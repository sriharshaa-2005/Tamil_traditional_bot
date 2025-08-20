from flask import Flask, request, jsonify, render_template_string
from SPARQLWrapper import SPARQLWrapper, JSON
from rdflib import Graph, URIRef, Literal, Namespace
from rdflib.namespace import RDF, RDFS
import pandas as pd
import re
import os
import requests
from transformers import MT5Tokenizer, MT5ForConditionalGeneration
import torch
import ast

# Load mT5 model
model_name = "google/mt5-small"
tokenizer = MT5Tokenizer.from_pretrained(model_name)
model = MT5ForConditionalGeneration.from_pretrained(model_name)

# Flask App
app = Flask(__name__)

# Constants
CSV_FILE = 'Tamil_dataset.csv'
TTL_FILE = 'tamil_data.ttl'
GRAPHDB_REPO = 'http://localhost:7200/repositories/tamil'
GRAPHDB_UPLOAD = 'http://localhost:7200/repositories/tamil/statements'
ENDPOINT = GRAPHDB_REPO
EX = Namespace("http://example.org/ayurveda#")
sparql = SPARQLWrapper(ENDPOINT)

# RDF conversion from CSV
def convert_csv_to_ttl():
    df = pd.read_csv(CSV_FILE)
    g = Graph()
    g.bind("ex", EX)
    g.bind("rdfs", RDFS)

    for _, row in df.iterrows():
        head = URIRef(EX + str(row['head']).strip().replace(" ", "_"))
        tail = URIRef(EX + str(row['tail']).strip().replace(" ", "_"))
        relation = 'ex:' + ''.join(w.capitalize() for w in row['relation'].strip().split())
        relation_uri = URIRef("http://example.org/ayurveda#" + relation.split(":")[1])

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

# Pattern to SPARQL mapping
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
        
def fetch_related_triples(entity_label_ta):
    query = f"""
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX ex: <http://example.org/ayurveda#>

    SELECT ?sLabel ?p ?oLabel WHERE {{
      {{
        ?s rdfs:label \"{entity_label_ta}\"@ta .
        ?s ?p ?o .
        ?s rdfs:label ?sLabel .
        ?o rdfs:label ?oLabel .
        FILTER(lang(?sLabel) = \"ta\" && lang(?oLabel) = \"ta\")
      }}
      UNION
      {{
        ?o rdfs:label \"{entity_label_ta}\"@ta .
        ?s ?p ?o .
        ?s rdfs:label ?sLabel .
        ?o rdfs:label ?oLabel .
        FILTER(lang(?sLabel) = \"ta\" && lang(?oLabel) = \"ta\")
      }}
    }}
    """
    sparql.setQuery(query)
    sparql.setReturnFormat(JSON)
    results = sparql.query().convert()

    triple_set = set()
    for b in results["results"]["bindings"]:
        subj = b["sLabel"]["value"]
        pred = b["p"]["value"].split("#")[-1]
        obj = b["oLabel"]["value"]
        triple_set.add((subj, pred, obj))  # removes duplicates automatically
    return list(triple_set)

@app.route("/")
def index():
    return render_template_string("""
    <!DOCTYPE html>
<html lang="ta">
<head>
  <meta charset="UTF-8">
  <title>Tamil Ayurveda Bot</title>
  <style>
    body { font-family: 'Segoe UI', sans-serif; background: #eef2f3; padding: 40px; text-align: center; }
    .container { background: white; max-width: 800px; margin: auto; border-radius: 10px; padding: 30px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
    input, button { padding: 10px; font-size: 18px; width: 80%; margin-top: 10px; border-radius: 6px; border: 1px solid #ccc; }
    button { background: #007BFF; color: white; cursor: pointer; border: none; margin: 5px; }
    button:hover { background: #0056b3; }
    pre { text-align: left; background: #f0f0f0; padding: 10px; border-radius: 6px; overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td { border: 1px solid #ccc; padding: 10px; font-size: 18px; }
    th { background: #e0e0e0; }
    .block { margin-top: 30px; text-align: left; }
  </style>
  <script src="https://unpkg.com/vis-network@9.1.2/dist/vis-network.min.js"></script>
  <link rel="stylesheet" href="https://unpkg.com/vis-network@9.1.2/dist/vis-network.min.css" />
</head>
<body>
  <div class="container">
    <h2>🌿 Tamil Herbal Wisdom Assistant </h2>
    <input type="text" id="input" placeholder="Enter or Speak Tamil label...">
    <br>
    <button onclick="ask()">Search</button>
    <button onclick="record()"> Speak</button>
    <div id="output" style="margin-top:20px"></div>
    <div id="network" style="width: 100%; height: 500px; border: 1px solid #ccc; margin-top: 30px;"></div>
  </div>

  <script>
  function ask() {
    const word = document.getElementById("input").value.trim();
    if (!word) return alert("Please speak or type a Tamil word.");
    document.getElementById("output").innerHTML = "🔍 Searching...";
    fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: word })
    })
    .then(res => res.json())
    .then(data => {
      let out = `<strong>Tamil Input:</strong> ${data.word}<br><br>`;
      if (data.blocks.length === 0) {
        out += `<p style='color:red'>No relevant RDF data found.</p>`;
      } else {
        for (const block of data.blocks) {
          out += `<div class='block'>`;
          out += `<strong>English Question:</strong> ${block.question}<br>`;
          out += `<strong>SPARQL Query:</strong><pre>${block.sparql}</pre>`;
          out += `<strong>🗓 Results:</strong><table><tr><th>பெயர்</th></tr>`;
          for (const v of block.values) {
            out += `<tr><td>${v}</td></tr>`;
          }
          out += `</table>`;
          out += `<p><strong>🔣 Tamil Sentence:</strong> <span style="color:black; font-weight: bold;">${block.sentence}</span></p>`;
          out += `</div>`;
        }
      }
      document.getElementById("output").innerHTML = out;

      if (data.graph) {
        const nodes = new vis.DataSet(data.graph.nodes);
        const edges = new vis.DataSet(data.graph.edges);
        const container = document.getElementById("network");
        const graphData = { nodes: nodes, edges: edges };
        const options = {
          nodes: { shape: "dot", size: 18, font: { size: 12 } },
          edges: { arrows: "to", font: { align: "middle", size: 14 } },
          physics: { stabilization: true }
        };
        new vis.Network(container, graphData, options);
      } else {
        document.getElementById("network").innerHTML = "";
      }
    });
  }

  function speak(text) {
    const synth = window.speechSynthesis;
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "ta-IN";
    synth.speak(utterance);
  }

  function record() {
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
      alert("Your browser doesn't support Tamil voice recognition. Please use Google Chrome.");
      return;
    }
    const recognition = new (window.SpeechRecognition || window.webkitSpeechRecognition)();
    recognition.lang = "ta-IN";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
    recognition.start();

    recognition.onresult = function(event) {
      const result = event.results[0][0].transcript;
      document.getElementById("input").value = result;
      ask();
    };

    recognition.onerror = function(event) {
      alert("Voice input error: " + event.error);
    };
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

            template = prompt_templates.get(predicate, {}).get(direction)
            if template:
                prompt_text = template.format(entity=entity, values=", ".join(unique_values))
                inputs = tokenizer(prompt_text, return_tensors="pt", max_length=64, truncation=True)
                outputs = model.generate(**inputs, max_length=64, num_beams=4, early_stopping=True)
                sentence = tokenizer.decode(outputs[0], skip_special_tokens=True)
                sentence = prompt_text
            else:
                sentence = "மன்னிக்கவும், உரை உருவாக டெம்ப்ளேட் இல்லை."

            triples = fetch_related_triples(entity)
            node_ids = set()
            added_edges = set()
            nodes, edges = [], []

            for subj, pred, obj in triples:
                if subj not in node_ids:
                    nodes.append({
                        "id": subj,
                        "label": subj,
                        "color": "#FF9933" if subj == entity else "#6699CC"
                    })
                    node_ids.add(subj)
                if obj not in node_ids:
                    nodes.append({
                        "id": obj,
                        "label": obj,
                        "color": "#FF9933" if obj == entity else "#6699CC"
                    })
                    node_ids.add(obj)
                edge_key = (subj, obj, pred)
                if edge_key not in added_edges:
                    edges.append({"from": subj, "to": obj, "label": pred})
                    added_edges.add(edge_key)

            blocks.append({
                "question": question.replace("EXAMPLE_TERM", entity),
                "sparql": sparql_query,
                "values": unique_values,
                "sentence": sentence
            })

            return jsonify({
                "word": user_input,
                "blocks": blocks,
                "graph": {"nodes": nodes, "edges": edges}
            })

    return jsonify({"word": user_input, "blocks": [], "graph": None})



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
