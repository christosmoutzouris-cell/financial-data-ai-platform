# Phase 7 — Kubernetes (Minikube) — Πλήρης Εξήγηση από το Μηδέν

**Data Engineer: Christos Moutzouris**

---

## Πρώτα: γιατί όχι απλά Docker Compose;

Το Docker Compose που ήδη έχεις κάνει εξαιρετική δουλειά για **1 μηχάνημα**: `docker compose up -d`
και όλα τα containers τρέχουν στο laptop/server σου. Αλλά έχει όρια:

| Πρόβλημα | Docker Compose | Kubernetes |
|---|---|---|
| Ένα container πεθαίνει | Δεν το ξανασηκώνει αυτόματα (εκτός `restart: always`, και πάλι όχι πάντα αξιόπιστο) | Το ξανασηκώνει αυτόματα, πάντα |
| Χρειάζεσαι 2ο μηχάνημα για scale | Δεν υποστηρίζεται out-of-the-box | Native — προσθέτεις node στο cluster |
| Θες 5 αντίγραφα του FastAPI για load | Πρέπει να τα ορίσεις χειροκίνητα | `replicas: 5` και τελείωσε |
| Deploy νέας έκδοσης χωρίς downtime | Δύσκολο | Native (Rolling Update) |
| "Ποιο container έχει πρόβλημα υγείας;" | Δεν ξέρει τι σημαίνει "υγιές" | Health checks (probes) built-in |

Με μια πρόταση: **Docker Compose = "τρέξε αυτά τα containers εδώ"**.
**Kubernetes = "διατήρησε αυτή την κατάσταση, ό,τι και να συμβεί, σε όποιο μηχάνημα χρειαστεί"**.
Είναι declarative: του λες *τι θέλεις* (π.χ. "θέλω πάντα 2 pods του finsight-api να τρέχουν"),
όχι *πώς να το κάνει*. Το Kubernetes αναλαμβάνει το "πώς" συνέχεια, στο background.

---

## Η αρχιτεκτονική ενός Kubernetes Cluster

```
Cluster
 │
 ├── Control Plane (ο "εγκέφαλος" — στο Minikube τρέχει σε 1 container/VM)
 │    ├── API Server     → η μόνη "πόρτα εισόδου". Το kubectl μιλάει ΜΟΝΟ σε αυτό.
 │    ├── etcd            → key-value database. ΟΛΗ η κατάσταση του cluster ζει εδώ.
 │    ├── Scheduler       → αποφασίζει ΠΟΙΟ node θα τρέξει κάθε νέο Pod
 │    └── Controller Manager → ο "επιτηρητής". Συνέχεια συγκρίνει
 │                              "τι θέλουμε" (etcd) vs "τι υπάρχει" και διορθώνει διαφορές
 │
 └── Worker Node(s) (εδώ τρέχουν τα πραγματικά containers σου)
      ├── kubelet        → agent σε κάθε node, μιλάει με το API Server,
      │                     λέει "ξεκίνα/σταμάτα αυτό το Pod εδώ"
      ├── kube-proxy      → διαχειρίζεται δικτύωση/routing μεταξύ Pods & Services
      └── Container Runtime (π.χ. containerd) → αυτό που πραγματικά τρέχει τα containers
```

**Minikube** = ένα ολόκληρο cluster (control plane + 1 worker node) μέσα σε 1 VM/container
στο laptop σου, μόνο για εκμάθηση/development. Σε production θα είχες πολλαπλά πραγματικά
μηχανήματα (π.χ. σε AWS EKS, Azure AKS).

**kubectl** = το CLI εργαλείο που στέλνει εντολές στο API Server. Κάθε φορά που γράφεις
`kubectl apply -f κάτι.yaml`, ουσιαστικά λες στο API Server "αποθήκευσε αυτή την επιθυμητή
κατάσταση στο etcd" — και μετά ο Controller Manager αναλαμβάνει να την πραγματοποιήσει.

---

## Τα βασικά "objects" (τα κομμάτια LEGO του Kubernetes)

### 1. Pod
Η **μικρότερη μονάδα** στο Kubernetes. Ένα Pod = 1 (συνήθως) container + shared network/storage.
Δεν φτιάχνεις Pods απευθείας συνήθως — τα διαχειρίζεται ένα Deployment (βλ. παρακάτω).

*Γιατί όχι απλά "container" σαν στο Docker;* Επειδή το Kubernetes χρειάζεται μια μονάδα που
μπορεί να περιέχει *παραπάνω* από ένα container που πρέπει να τρέχουν πάντα μαζί στο ίδιο
network namespace (π.χ. main container + "sidecar" για logging). Στο FinSight σου, κάθε Pod
έχει μόνο 1 container (το FastAPI), οπότε στην πράξη Pod ≈ container.

### 2. Deployment
Λέει στο Kubernetes: *"θέλω πάντα N αντίγραφα (replicas) αυτού του Pod να τρέχουν"*.
Το Deployment δεν "τρέχει" το ίδιο — δημιουργεί από πίσω ένα **ReplicaSet**, που είναι αυτό
που πραγματικά μετράει "έχω 2 pods; ναι/όχι, αν όχι φτιάξε άλλο".

Στο δικό σου `03-deployment.yaml`:
```yaml
replicas: 2                    # θέλω πάντα 2 pods του finsight-api
selector:
  matchLabels:
    app: finsight-api           # "ψάξε pods με αυτή την ετικέτα για να τα μετρήσεις"
template:                       # το "καλούπι" — πώς μοιάζει κάθε νέο pod
  metadata:
    labels:
      app: finsight-api          # η ετικέτα που θα πάρει κάθε pod που φτιάχνεται
  spec:
    containers: [...]
```
Αν ένα pod πεθάνει (crash, OOM killed, node έπεσε), το Deployment/ReplicaSet **το ξανασηκώνει
αυτόματα**. Αυτό λέγεται **self-healing** — δεν χρειάζεται να κάνεις τίποτα εσύ.

**Rolling Update**: όταν αλλάζεις το image (νέα έκδοση κώδικα) και κάνεις
`kubectl rollout restart`, το Deployment σκοτώνει τα παλιά pods ΣΤΑΔΙΑΚΑ και φτιάχνει νέα,
ώστε να ΜΗΝ υπάρχει στιγμή με 0 διαθέσιμα pods (zero-downtime deploy). Το
`maxUnavailable: 0, maxSurge: 1` στο δικό σου αρχείο σημαίνει "ποτέ μην πέσεις κάτω από τα
τρέχοντα pods, φτιάξε 1 extra πριν σκοτώσεις κάποιο παλιό".

### 3. Service
Τα Pods είναι **θνητά** — κάθε φορά που ξαναφτιάχνεται ένα pod, παίρνει **νέα IP διεύθυνση**.
Αν το FastAPI χρειαζόταν να ξέρει τη σταθερή διεύθυνση κάποιου άλλου pod, θα έσπαγε συνέχεια.

Το **Service** είναι μια **σταθερή "πόρτα εισόδου"** που δείχνει πάντα στα σωστά pods,
ανεξάρτητα από το πόσες φορές αυτά αλλάζουν IP. Λειτουργεί με **label selector** — "βρες
όλα τα pods με ετικέτα `app: finsight-api` και μοίρασε το traffic ανάμεσά τους" (load
balancing built-in).

Υπάρχουν 3 τύποι που χρησιμοποιείς:
- **ClusterIP** (default) — προσβάσιμο ΜΟΝΟ μέσα στο cluster, μεταξύ pods
- **NodePort** — ανοίγει ένα port (π.χ. 30088) στο ίδιο το node, ώστε να μπεις απ' έξω. Αυτό
  χρησιμοποιείς στο `04-service.yaml` για να χτυπάς το FastAPI από τον browser/Postman σου.
- **ExternalName** — δεν δείχνει σε pods, δείχνει σε ένα **εξωτερικό DNS name**. Αυτό
  χρησιμοποιείς στο `02-external-postgres.yaml`: τα pods μέσα στο cluster ζητάνε
  "finsight-postgres-external" και το Kubernetes το μεταφράζει σε `host.minikube.internal`
  (δηλαδή στο ίδιο σου το laptop, όπου τρέχει το Postgres μέσω Docker Compose).

### 4. ConfigMap
Απλά **key-value ζευγάρια μη-ευαίσθητων ρυθμίσεων** (π.χ. `DB_HOST`, `DB_PORT`), που τα
"εγχέεις" ως environment variables μέσα στο container. Γιατί όχι hardcoded στο Dockerfile;
Γιατί έτσι μπορείς να αλλάξεις τη ρύθμιση (π.χ. DB_HOST) **χωρίς να ξαναχτίσεις το image**.

### 5. Secret
Ίδια λογική με το ConfigMap, αλλά για **ευαίσθητα δεδομένα** (password, API keys). Η μόνη
πραγματική διαφορά τεχνικά είναι ότι το Kubernetes το αποθηκεύει base64-encoded (ΟΧΙ
κρυπτογραφημένο by default — αυτό είναι κοινή παρανόηση!) και υπάρχουν πρόσθετοι μηχανισμοί
RBAC για να περιορίσεις ποιος μπορεί να το διαβάσει. Γι' αυτό στο δικό σου `01-secret.yaml`
έχω βάλει προειδοποίηση να μην το κάνεις commit στο GitHub με πραγματικό password.

### 6. Namespace
Ένας "εικονικός φάκελος" μέσα στο cluster για να ομαδοποιείς resources. Το `finsight`
namespace σου κρατάει όλα τα FinSight resources ξεχωριστά από οτιδήποτε άλλο (π.χ. system
resources του Minikube). Χρήσιμο όταν το cluster μεγαλώνει και έχεις πολλά projects.

### 7. Probes (Readiness & Liveness)
Το Kubernetes **δεν ξέρει από μόνο του** αν το FastAPI σου είναι "έτοιμο" — πρέπει να του πεις.
- **readinessProbe**: "μην στέλνεις traffic σε αυτό το pod μέχρι να απαντήσει επιτυχώς εδώ".
  Χρήσιμο στο startup (π.χ. αν το FastAPI χρειάζεται 5 δευτ. να συνδεθεί στη Postgres).
- **livenessProbe**: "αν αυτό αποτυγχάνει επανειλημμένα, κάτι έχει κολλήσει — κάνε restart
  το pod". Διαφορετικό interval/threshold από το readiness γιατί εξυπηρετεί άλλο σκοπό.

### 8. Resources (requests & limits)
```yaml
requests: { cpu: "100m", memory: "128Mi" }   # "χρειάζομαι ΤΟΥΛΑΧΙΣΤΟΝ τόσο" — used for scheduling
limits:   { cpu: "500m", memory: "512Mi" }   # "ΜΗΝ ΞΕΠΕΡΑΣΕΙΣ τόσο" — hard cap
```
`100m` = 0.1 CPU core. Το **request** χρησιμοποιείται από τον Scheduler για να αποφασίσει σε
ποιο node χωράει το pod. Το **limit** είναι σκληρό όριο — αν το container ξεπεράσει το memory
limit, γίνεται **OOMKilled** (Out Of Memory) και ξανασηκώνεται.

---

## Πώς συνδέονται όλα μαζί: Labels & Selectors

Αυτό είναι το "κόλπο" που κάνει όλο το σύστημα να δουλεύει: **labels** (ετικέτες σε key-value
μορφή, π.χ. `app: finsight-api`) μπαίνουν πάνω σε Pods, και **selectors** (σε Deployments,
Services) λένε "βρες ό,τι έχει αυτή την ετικέτα". Δεν υπάρχει κάποιο hardcoded "pod #1, pod #2"
— όλα λειτουργούν δυναμικά μέσω ετικετών.

```
Deployment (selector: app=finsight-api) ──δημιουργεί──> Pod (label: app=finsight-api)
                                                              ↑
Service (selector: app=finsight-api) ──στέλνει traffic σε────┘
```

---

## Ο κύκλος ζωής όταν κάνεις `kubectl apply -f deployment.yaml`

1. `kubectl` στέλνει το YAML στο **API Server**
2. Το API Server το αποθηκεύει στο **etcd** ως "επιθυμητή κατάσταση"
3. Ο **Controller Manager** βλέπει: "θέλουμε 2 pods, υπάρχουν 0" → ζητάει από το ReplicaSet
   να φτιάξει 2 Pods
4. Ο **Scheduler** αποφασίζει σε ποιο node θα μπει κάθε Pod (στο Minikube έχεις μόνο 1 node)
5. Το **kubelet** του node βλέπει ότι πρέπει να τρέξει ένα νέο Pod, λέει στο **Container
   Runtime** να τραβήξει το image και να ξεκινήσει το container
6. Το **kube-proxy** ενημερώνει το routing ώστε το Service να ξέρει να στέλνει traffic στο
   νέο Pod, μόλις περάσει το readinessProbe

Όλο αυτό γίνεται μέσα σε δευτερόλεπτα, χωρίς να το βλέπεις — γι' αυτό κάνεις
`kubectl get pods -n finsight -w` για να το παρακολουθήσεις live.

---

## Docker Compose ↔ Kubernetes: αντιστοιχία εννοιών

| Docker Compose | Kubernetes | Σημείωση |
|---|---|---|
| `docker-compose.yml` service | Deployment + Pod | Compose = 1 container, K8s Deployment = N αντίγραφα |
| `depends_on` | δεν υπάρχει άμεσο αντίστοιχο | Στο K8s χρησιμοποιείς readinessProbe + retry logic στην εφαρμογή |
| `environment:` | ConfigMap / Secret | K8s τα ξεχωρίζει σε sensitive/non-sensitive |
| `ports: "8088:8088"` | Service (NodePort) | Στο K8s το port-mapping είναι ξεχωριστό object |
| `restart: always` | Deployment (built-in) | Στο K8s είναι default συμπεριφορά, όχι flag |
| `docker-compose up -d` | `kubectl apply -f .` | Και τα δύο είναι declarative |
| container name | Pod name (auto-generated) | π.χ. `finsight-api-7d9f8c-xk2p1` |

---

## Χρήσιμες εντολές `kubectl` για αρχή

```bash
kubectl get pods -n finsight              # λίστα pods
kubectl get all -n finsight               # όλα τα resources του namespace
kubectl describe pod <name> -n finsight   # πλήρης λεπτομέρεια — πρώτο εργαλείο debugging
kubectl logs <pod-name> -n finsight       # logs ενός pod
kubectl logs -f deploy/finsight-api -n finsight   # live logs (follow)
kubectl exec -it <pod-name> -n finsight -- /bin/bash   # μπες ΜΕΣΑ στο container
kubectl delete pod <name> -n finsight     # σκότωσέ το χειροκίνητα (θα δεις self-healing)
```

---

## Επόμενο βήμα

Τώρα που ξέρεις τι κάνει το κάθε ένα, γύρνα στο `README.md` του `/k8s` φακέλου και τρέξε τα
βήματα 1–5 (minikube start → build image → apply → curl το API). Αν κάτι δεν δουλέψει,
`kubectl describe pod` και `kubectl logs` είναι τα 2 πρώτα εργαλεία που θα σου δείξουν γιατί.
