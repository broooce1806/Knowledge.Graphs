def get_dashboard_html() -> str:
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Triple Quality Evaluation Dashboard</title>
        <style>
            :root {
                --primary: #4f46e5;
                --bg: #111827;
                --card-bg: #1f2937;
                --text: #f3f4f6;
                --text-muted: #9ca3af;
                --success: #10b981;
                --warning: #f59e0b;
                --border: #374151;
            }
            body { 
                font-family: 'Inter', system-ui, sans-serif; 
                background: var(--bg); 
                color: var(--text); 
                margin: 0; 
                padding: 2rem; 
            }
            .header { text-align: center; margin-bottom: 3rem; }
            .header h1 { margin-bottom: 0.5rem; background: linear-gradient(to right, #4f46e5, #ec4899); -webkit-background-clip: text; color: transparent; }
            .header p { color: var(--text-muted); }
            
            button {
                background: linear-gradient(135deg, #4f46e5, #3b82f6);
                color: white;
                border: none;
                padding: 12px 24px;
                border-radius: 8px;
                font-weight: 600;
                cursor: pointer;
                transition: transform 0.2s, box-shadow 0.2s;
                font-size: 16px;
            }
            button:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(79, 70, 229, 0.4); }
            button:disabled { opacity: 0.6; cursor: not-allowed; transform: none; box-shadow: none; }
            
            .controls { display: flex; gap: 1rem; justify-content: center; margin-bottom: 2rem; }
            
            .summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1.5rem; margin-bottom: 3rem; display: none; }
            .card { background: var(--card-bg); padding: 1.5rem; border-radius: 12px; border: 1px solid var(--border); box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
            .card h3 { margin-top: 0; color: var(--text-muted); font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.05em; }
            .card .score { font-size: 2.5rem; font-weight: 700; margin: 0.5rem 0; color: var(--success); }
            
            .loader { border: 4px solid var(--border); border-top: 4px solid var(--primary); border-radius: 50%; width: 24px; height: 24px; animation: spin 1s linear infinite; display: none; margin: 0 auto; }
            @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
            
            .results { display: flex; flex-direction: column; gap: 2rem; }
            .result-item { background: var(--card-bg); border-radius: 12px; border: 1px solid var(--border); overflow: hidden; display: none; }
            .result-header { background: rgba(0,0,0,0.2); padding: 1.5rem; border-bottom: 1px solid var(--border); }
            .result-header h2 { margin: 0; font-size: 1.25rem; }
            .result-category { font-size: 0.8rem; color: var(--primary); font-weight: bold; text-transform: uppercase; margin-top: 0.5rem; display: inline-block; padding: 2px 8px; background: rgba(79, 70, 229, 0.1); border-radius: 4px;}
            
            .comparison-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1px; background: var(--border); }
            .col { background: var(--card-bg); padding: 1.5rem; }
            .col h4 { margin-top: 0; border-bottom: 1px solid var(--border); padding-bottom: 0.5rem; color: #60a5fa; }
            .col-baseline h4 { color: var(--text-muted); }
            
            .answer { line-height: 1.6; margin-bottom: 1rem; font-size: 0.95rem; }
            .scores { display: flex; gap: 1rem; margin-top: 1.5rem; background: rgba(0,0,0,0.2); padding: 0.75rem; border-radius: 8px; }
            .score-item { flex: 1; text-align: center; }
            .score-label { font-size: 0.7rem; color: var(--text-muted); text-transform: uppercase; }
            .score-val { font-weight: bold; font-size: 1.2rem; }
            .score-val.high { color: var(--success); }
            .score-val.med { color: var(--warning); }
            .score-val.low { color: #ef4444; }
            
            .reasoning { font-size: 0.8rem; color: var(--text-muted); margin-top: 1rem; font-style: italic; }
            .meta { font-size: 0.8rem; color: var(--text-muted); margin-top: 1rem; text-align: right; border-top: 1px dotted var(--border); padding-top: 0.5rem; }
            
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Triple Quality Evaluation</h1>
            <p>Comparing baseline raw PDF text answers against structured KG triples</p>
        </div>
        
        <div class="controls">
            <button id="btnMaterialize" onclick="materialize()">1. Materialize KG Embeddings</button>
            <button id="btnRun" onclick="runBenchmark()">2. Run Benchmark</button>
        </div>
        
        <div id="loader" class="loader"></div>
        <div style="text-align: center; margin-top: 1rem; color: var(--text-muted);" id="statusText"></div>
        
        <div id="summary" class="summary-cards">
            <div class="card">
                <h3>Graph RAG (Triples) — Faithfulness</h3>
                <div class="score" id="g_f">0.0</div>
                <p style="font-size: 0.85rem; color: var(--text-muted);">Meaning preservation from source PDFs</p>
            </div>
            <div class="card">
                <h3>KG Embeddings — Faithfulness</h3>
                <div class="score" id="k_f">0.0</div>
                <p style="font-size: 0.85rem; color: var(--text-muted);">Meaning preservation of embedded triples</p>
            </div>
            <div class="card">
                <h3>Graph RAG (Triples) — Precision</h3>
                <div class="score" id="g_p">0.0</div>
                <p style="font-size: 0.85rem; color: var(--text-muted);">Structure and specificity</p>
            </div>
        </div>
        
        <div id="results" class="results"></div>

        <script>
            function setStatus(msg, loading) {
                document.getElementById('statusText').innerText = msg;
                document.getElementById('loader').style.display = loading ? 'block' : 'none';
            }
            
            function getScoreClass(val) {
                if (val > 4) return 'high';
                if (val >= 3) return 'med';
                return 'low';
            }

            async function materialize() {
                document.getElementById('btnMaterialize').disabled = true;
                setStatus("Querying GraphDB and embedding triples into ChromaDB...", true);
                
                try {
                    const res = await fetch('/eval/materialize-kg-embeddings', { method: 'POST' });
                    const data = await res.json();
                    if(res.ok){
                      setStatus(`Successfully embedded ${data.embedded_count} triples.`, false);
                    } else {
                      setStatus(`Error: ${data.detail}`, false);
                    }
                } catch (e) {
                    setStatus(`Error: ${e.message}`, false);
                }
                document.getElementById('btnMaterialize').disabled = false;
            }

            async function runBenchmark() {
                const btn = document.getElementById('btnRun');
                btn.disabled = true;
                setStatus("Running benchmark across all questions... this takes about 60-90 seconds (waiting on GPT-4o)...", true);
                document.getElementById('summary').style.display = 'none';
                document.getElementById('results').innerHTML = '';
                
                try {
                    const res = await fetch('/eval/benchmark', { method: 'POST' });
                    const data = await res.json();
                    
                    if(!res.ok){
                       setStatus(`Error: ${data.detail}`, false);
                       btn.disabled = false;
                       return;
                    }
                    
                    document.getElementById('g_f').innerText = data.aggregate_scores.graph_rag.faithfulness.toFixed(1);
                    document.getElementById('k_f').innerText = data.aggregate_scores.kg_embed_rag.faithfulness.toFixed(1);
                    document.getElementById('g_p').innerText = data.aggregate_scores.graph_rag.precision.toFixed(1);
                    document.getElementById('summary').style.display = 'grid';
                    
                    const container = document.getElementById('results');
                    data.details.forEach((item, index) => {
                        const vr = item.results.vector_rag;
                        const gr = item.results.graph_rag;
                        const kr = item.results.kg_embed_rag;
                        
                        const div = document.createElement('div');
                        div.className = 'result-item';
                        div.style.display = 'block';
                        
                        div.innerHTML = `
                            <div class="result-header">
                                <h2>Q${index+1}: ${item.question}</h2>
                                <div class="result-category">${item.category}</div>
                            </div>
                            <div class="comparison-grid">
                                <div class="col col-baseline">
                                    <h4>Vector RAG (Raw PDF Baseline)</h4>
                                    <div class="answer">${vr.answer.replace(/\\n/g, '<br>')}</div>
                                    <div class="meta">${vr.latency_ms.toFixed(0)} ms latency</div>
                                </div>
                                <div class="col">
                                    <h4>Graph RAG (Structured Triples)</h4>
                                    <div class="answer">${gr.answer.replace(/\\n/g, '<br>')}</div>
                                    <div class="scores">
                                        <div class="score-item"><div class="score-label">Faithful</div><div class="score-val ${getScoreClass(gr.scores.faithfulness)}">${gr.scores.faithfulness}/5</div></div>
                                        <div class="score-item"><div class="score-label">Complete</div><div class="score-val ${getScoreClass(gr.scores.completeness)}">${gr.scores.completeness}/5</div></div>
                                        <div class="score-item"><div class="score-label">Precision</div><div class="score-val ${getScoreClass(gr.scores.precision)}">${gr.scores.precision}/5</div></div>
                                    </div>
                                    <div class="reasoning">Justification: ${gr.scores.reasoning}</div>
                                    <div class="meta">${gr.latency_ms.toFixed(0)} ms | ${gr.triples_used} triples used</div>
                                </div>
                                <div class="col">
                                    <h4>KG Embed RAG (Embedded Triples)</h4>
                                    <div class="answer">${kr.answer.replace(/\\n/g, '<br>')}</div>
                                    <div class="scores">
                                        <div class="score-item"><div class="score-label">Faithful</div><div class="score-val ${getScoreClass(kr.scores.faithfulness)}">${kr.scores.faithfulness}/5</div></div>
                                        <div class="score-item"><div class="score-label">Complete</div><div class="score-val ${getScoreClass(kr.scores.completeness)}">${kr.scores.completeness}/5</div></div>
                                        <div class="score-item"><div class="score-label">Precision</div><div class="score-val ${getScoreClass(kr.scores.precision)}">${kr.scores.precision}/5</div></div>
                                    </div>
                                    <div class="reasoning">Justification: ${kr.scores.reasoning}</div>
                                    <div class="meta">${kr.latency_ms.toFixed(0)} ms | ${kr.statements_used} statements used</div>
                                </div>
                            </div>
                        `;
                        container.appendChild(div);
                    });
                    
                    setStatus("Benchmark complete.", false);
                } catch (e) {
                    setStatus(`Error: ${e.message}`, false);
                }
                btn.disabled = false;
            }
        </script>
    </body>
    </html>
    """
