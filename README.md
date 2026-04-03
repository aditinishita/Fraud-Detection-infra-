
For detailed component interactions, see the [v7 Blueprint](docs/v7_blueprint.md).

---

## Prerequisites

- **Python 3.8–3.11**
- **Docker** and **Docker Compose** (for Kafka, Redis, Triton)
- **Make** (optional, for using the provided Makefile)
- **NVIDIA GPU** (optional, for GPU‑accelerated inference; Triton can run on CPU)

---

Project is now ready and pushed to GitHub. Here is the final consolidated list of commands to run every component of the system:

1️⃣ Background Services (Infrastructure)
Start these first. They run inside Docker containers.

bash
# Start Kafka, Redis, and Triton Inference Server
make docker-up
# Check if everything is healthy
docker ps
2️⃣ API & Ingestion (The "Brain")
Run these in separate terminal windows.

Terminal 2: Scoring API

bash
# Start the AI scoring server (Runs on http://localhost:8005)
make api
Terminal 3: Kafka Consumer

bash
# Start ingesting transactions from Kafka
make ingest
3️⃣ Monitoring & Debugging
Useful for seeing what's happening inside the system.

Task	Command
Check API Health	curl http://localhost:8005/v1/health
View Service Logs	make docker-logs
Kafka UI	Open http://localhost:8080 in your browser
Metrics	curl http://localhost:8006/metrics
4️⃣ Maintenance & Rebuilds
Use these if you need to recover data or clean up.

bash
# Rebuild the graph from Kafka state if Redis is wiped
make rebuild
# Replay failed transactions from Dead Letter Queue
make dlq-replay
# Clean up temporary files
make clean
🧪 System Verification
To verify the code quality and run the test suite:

bash
# Run all integration and unit tests
make test
# Check code for linting errors
make lint
