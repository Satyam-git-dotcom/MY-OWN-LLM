# Synapse
With JDK 22, Ollama, nomic-embed-text and llama3.2 installed, start Ollama and run this from the extracted project folder.

    ./gradlew bootRun --args='--server.address=127.0.0.1'

Open http://localhost:8080/ for the workspace or http://localhost:8080/landing.html for the landing page. The first Gradle build may require network access. The workspace uses local assets. Documents and vectors are held in memory and reset on restart.
