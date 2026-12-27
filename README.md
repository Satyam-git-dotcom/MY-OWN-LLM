# Synapse

Search your notes, ask questions about them, and explore how a vector index connects related items. Synapse runs locally with Java, Spring Boot, and Ollama.

![Synapse landing page with a rotating 3D point cloud and the headline Think in connections](docs/screenshots/landing.png)

## Run locally

Install [JDK 22](https://jdk.java.net/archive/), Git, and [Ollama](https://ollama.com/download). Start Ollama, then run the following commands in a terminal.

```sh
git clone https://github.com/Satyam-git-dotcom/MY-OWN-LLM.git
cd MY-OWN-LLM
ollama pull nomic-embed-text
ollama pull llama3.2
./gradlew bootRun --args='--server.address=127.0.0.1'
```

On Windows, use `gradlew.bat bootRun --args="--server.address=127.0.0.1"` for the last step. The first build and model downloads require internet access.

Open the [workspace](http://localhost:8080/) or the [landing page](http://localhost:8080/landing.html). You can explore the seeded vector index without Ollama. Document indexing and chat require the local models.

**Storage is in memory.** Restarting the server clears added documents and vectors. Keep copies of your source files.

## Ask a question about your notes

In **Documents**, drop a Markdown or plain text file into the upload area, or paste a passage and give it a title. Select **Embed and index** and wait for the document to appear in the library.

![Documents view with an example release note ready to index and the library on the right](docs/screenshots/documents.png)

In **Chat**, ask a question such as “Who coordinates the rollout?” Adjust **Passages** to retrieve between two and five excerpts. Expand a source below the answer to check what the model used. The model can also draw on general knowledge, so verify important claims against the original text.

![Chat workspace with a dotted wave above the question composer and passage control](docs/screenshots/chat.png)

## Explore the index

Open [Vector space](http://localhost:8080/#vectors) and search for `computer`. Switch between HNSW, KD-tree, and brute force to compare the results. The numbered points correspond to the IDs in the nearest-neighbor cards.

### 2D map

The map projects the demo vectors onto two dimensions with PCA. Lines connect points that meet the cosine similarity threshold. Select a point, use the arrow keys on the map, or choose **Inspect node** to read its metadata.

![2D map showing groups of numbered points and highlighted search results](docs/screenshots/map.png)

The t-SNE and UMAP previews transform PCA coordinates. They are visual approximations. The map also separates overlapping labels, so use the distances on the result cards for comparisons.

### HNSW graph

Open the [HNSW example](http://localhost:8080/?q=computer#hnsw). Choose an index layer and select a node to inspect its links. The ring keeps labels visible while you explore the graph. Connections represent index edges, and spacing around the ring has no distance meaning.

![HNSW layer with a ring of numbered nodes, highlighted matches and nearest-neighbor cards](docs/screenshots/hnsw.png)

## How retrieval works

| Component | What it does |
| --- | --- |
| Document search | Splits documents into overlapping passages and uses Ollama’s `nomic-embed-text` to generate 768-dimensional embeddings. |
| Chat | Retrieves passages for a question and sends them with the prompt to local `llama3.2`. |
| Vector playground | Starts with 20 demo vectors. Keyword-based 16-dimensional vectors power the map and graph, including a separate representation of each indexed document. |
| Browser interface | Uses Canvas for the wave, landing artwork and 2D map, and vis-network for HNSW. The frontend assets are served locally. |

The graph illustrates the demo index. Its search results can differ from the passages retrieved for chat.

## Motion and controls

Use **Pause motion** on the chat welcome screen or **Pause** on the landing page to stop ambient animation. Synapse respects the system reduced-motion setting. Drag the landing artwork or focus it and press the arrow keys to rotate it manually. Optional audio feedback is available under **Map controls**.

## Development

Run `./gradlew test` to execute the Java tests. The [frontend](src/main/resources/static/) and [Java implementation](src/main/java/com/example/vectordb/) live in the same Spring Boot project.

The interface includes [Familjen Grotesk](src/main/resources/static/OFL.txt) and [vis-network](https://github.com/visjs/vis-network).
