# DEPLOYMENT SU AWS (ECS FARGATE & LOAD BALANCING)

## 1. Architettura di Deployment
L'infrastruttura di produzione è completamente Serverless e basata su tre componenti principali:
- **Application Load Balancer (ALB):** Punto di ingresso pubblico (porta 80 HTTP) che riceve il traffico, esegue i controlli di salute (*Health Check*) e instrada le richieste.
- **Compute Layer (AWS ECS Fargate):** Esegue il container Docker con FastAPI e Gradio in modalità Serverless (senza gestione di macchine virtuali).
- **Monitoring (AWS CloudWatch):** Raccoglie log in tempo reale e metriche di prestazione del container.
- **Automazione CI/CD (GitHub Actions):** Esegue il build, il push su Docker Hub e il deploy automatico su ECS ad ogni push sul branch `main`.

---

## 2. Configurazione IAM (Governance & Sicurezza)
Non utilizzare l'account Root. Creare un utente dedicato per le operazioni DevOps e CI/CD.

### A. Utente IAM (`devops-admin`)
- **Percorso:** AWS Console ➔ IAM ➔ Users ➔ Add User (nome: `devops-admin`).
- **Policy da allegare:**
  1. `AmazonEC2FullAccess` (Gestione rete, VPC e Security Groups)
  2. `AmazonECS_FullAccess` (Gestione Cluster, Task e Servizi)
  3. `ElasticLoadBalancingFullAccess` (Gestione Load Balancer e Target Groups)
  4. `CloudWatchLogsFullAccess` (Gestione Log applicativi)
- **Credenziali:** Nella scheda *Security credentials* generare una **Access Key (CLI)** e salvare `Access Key ID` e `Secret Access Key`.

### B. Ruolo di Esecuzione ECS (`ecsTaskExecutionRole`)
- **Percorso:** IAM ➔ Roles ➔ Create role ➔ Servizio: *Elastic Container Service (Task)*.
- **Policy:** `AmazonECSTaskExecutionRolePolicy` (permette a Fargate di inviare log a CloudWatch e fare il pull dei container).

---

## 3. Rete e Firewall (VPC & Security Groups)
Utilizzare la Default VPC con due Security Group dedicati:

### A. Security Group Load Balancer (`alb-telco-sg`)
- **Percorso:** EC2 ➔ Security Groups ➔ Create security group.
- **Inbound Rules:** `HTTP` | Porta `80` | Source: `Anywhere-IPv4` (`0.0.0.0/0`).
- **Outbound Rules:** `All traffic` verso `0.0.0.0/0`.

### B. Security Group Container ECS (`ecs-telco-sg`)
- **Percorso:** EC2 ➔ Security Groups ➔ Create security group.
- **Inbound Rules:** `Custom TCP` | Porta `8000` | Source: selezionare `alb-telco-sg` *(il container risponde solo alle chiamate filtrate dal Load Balancer)*.
- **Outbound Rules:** `All traffic` verso `0.0.0.0/0` *(necessario per scaricare l'immagine da Docker Hub)*.

---

## 4. Target Group & Application Load Balancer

### A. Creazione Target Group (`tg-telco-churn`)
1. **Percorso:** EC2 ➔ Target Groups ➔ Create target group.
2. **Target type:** `IP addresses` *(obbligatorio per Fargate)*.
3. **Protocol / Port:** `HTTP` : `8000`.
4. **Health check path:** `/` *(FastAPI risponde `{"status":"ok"}`)*.
5. Cliccare **Next** e poi **Create target group** (senza inserire IP manuali).

### B. Creazione Load Balancer (`alb-telco-churn`)
1. **Percorso:** EC2 ➔ Load Balancers ➔ Create load balancer ➔ *Application Load Balancer*.
2. **Scheme:** `Internet-facing` | **IP address type:** `IPv4`.
3. **Mappings:** Selezionare Default VPC e almeno 2 Subnet pubbliche.
4. **Security groups:** Selezionare solo `alb-telco-sg`.
5. **Listeners and routing:** Protocollo `HTTP:80` ➔ Forward to: `tg-telco-churn`.
6. Cliccare **Create load balancer** e copiare il **DNS Name** generato.

---

## 5. Configurazione ECS (Cluster, Task & Service)

### A. Creazione Cluster (`telco-churn-cluster`)
- **Percorso:** ECS ➔ Clusters ➔ Create cluster.
- **Nome:** `telco-churn-cluster` | **Infrastruttura:** *AWS Fargate (serverless)*.

### B. Creazione Task Definition (`telco-churn-task`)
1. **Percorso:** ECS ➔ Task definitions ➔ Create new task definition.
2. **Launch type:** `Fargate` | **CPU:** `0.5 vCPU` | **Memory:** `1 GB`.
3. **Task execution role:** `ecsTaskExecutionRole`.
4. **Container details:**
   - **Name:** `telco-churn-container`
   - **Image URI:** `docker.io/l0ssfx/telco-churn:latest`
   - **Port:** `8000 TCP`
   - **Logging:** Spuntare *Use log collection* (CloudWatch: `/ecs/telco-churn-task`).

### C. Creazione Servizio ECS (`telco-churn-service`)
1. Entrare nel Cluster ➔ Scheda *Services* ➔ Cliccare **Create**.
2. **Launch type:** `Fargate` | **Family:** `telco-churn-task` (Latest).
3. **Service name:** `telco-churn-service` | **Desired tasks:** `1`.
4. **Networking:** Selezionare Default VPC, Subnet pubbliche, Security group `ecs-telco-sg`, e **Public IP: Turned on**.
5. **Load balancing:** Selezionare *Application Load Balancer*, associare `alb-telco-churn`, listener `80:HTTP` e target group `tg-telco-churn`.
6. Cliccare **Create**.

---

## 6. Automazione CI/CD (GitHub Actions)

### A. Configurazione GitHub Secrets
Nel repository GitHub ➔ *Settings* ➔ *Secrets and variables* ➔ *Actions*:
- `DOCKERHUB_USERNAME`: Username Docker Hub
- `DOCKERHUB_TOKEN`: Personal Access Token Docker Hub
- `AWS_ACCESS_KEY_ID`: Access Key ID dell'utente `devops-admin`
- `AWS_SECRET_ACCESS_KEY`: Secret Access Key dell'utente `devops-admin`
- `AWS_REGION`: `us-east-1`

### B. Pipeline Workflow (`.github/workflows/ci.yaml`)
Ad ogni `git push` su `main`, la pipeline:
1. Compila l'immagine Docker con il codice aggiornato.
2. Esegue il push su Docker Hub (`l0ssfx/telco-churn:latest`).
3. Si autentica su AWS e lancia il comando:
   ```bash
   aws ecs update-service --cluster telco-churn-cluster --service telco-churn-service --force-new-deployment
   ```
4. ECS scarica automaticamente la nuova versione ed effettua un *Rolling Update* senza disservizi.

---

## 7. Verifica e Policy Risparmio Costi

### Verifica Funzionamento:
- **API Status:** `http://<ALB-DNS-NAME>/` (Risposta: `{"status":"ok"}`)
- **Dashboard Web Gradio:** `http://<ALB-DNS-NAME>/ui`
- **Endpoint Predizione:** `POST http://<ALB-DNS-NAME>/predict`

### Gestione Costi (Cost-Control):
Per non consumare budget quando il servizio non è in uso:
1. ECS ➔ Clusters ➔ `telco-churn-cluster` ➔ `telco-churn-service` ➔ **Update service**.
2. Impostare **Desired tasks: `0`** per spegnere il container a costo zero.
3. Per riaccenderlo, ripetere impostando **Desired tasks: `1`**.
