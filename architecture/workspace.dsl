/*
 * FedCost - C4 model (Structurizr DSL)
 * Render: paste into https://structurizr.com/dsl (or Structurizr Lite), then export PNG/SVG per view.
 * Scope note: the prototype runs every hospital as a Flower simulation node on one machine, and the
 * exclusion preview evaluates on test features pooled at the server. Both are marked below as
 * "prototype" so the diagrams do not overstate the deployment.
 */
workspace "FedCost" "Class-level cost of protection and exclusion in federated medical imaging" {

    !identifiers hierarchical

    model {
        operator = person "Federation Operator" "Runs the hospital federation; decides whether to exclude, keep or re-admit a hospital."
        auditor = person "Auditor / Clinical Reviewer" "Reviews which hospital was excluded, when, why, and at what class-level cost."

        hospital = softwareSystem "Hospital Site (x6)" "One Fed-ISIC2019 center. Keeps its dermoscopy images and labels on site." "External"
        dataset = softwareSystem "Fed-ISIC2019 (FLamby / Hugging Face)" "23,247 dermoscopy images, 6 real centers, 8 classes. CC BY-NC 4.0." "External"
        backbone = softwareSystem "Pretrained EfficientNet-B0" "torchvision IMAGENET1K_V1 weights, frozen feature extractor." "External"

        fedcost = softwareSystem "FedCost" "Measures which disease class pays for robust aggregation, DP or excluding a hospital, and shows it at decision time." {

            extractor = container "Feature Extraction Pipeline" "Turns each center's images into 1280-d features once. Run offline." "Python, PyTorch, torchvision" "Batch"
            client = container "Hospital Client" "Trains the linear softmax head on local features; sends weights and per-class telemetry only." "Python, Flower 1.39 ClientApp, NumPy" {
                localTrain = component "Local Trainer" "Mini-batch SGD on the linear head; optional record-level DP-SGD (clipping + Gaussian noise)." "engine.local_train"
                telemetry = component "Telemetry Reporter" "Per-class recall on local validation data, update norm, clipped fraction under DP." "client_app.py"
                attack = component "Label-Flip Attack (experiment only)" "Replaces y with 7 - y at one chosen center." "engine.run"
            }
            features = container "Local Feature Store" "center_k_{train,test}.npz per hospital. Never leaves the site in a real deployment." "NumPy .npz files" "Store"

            server = container "Federation Server" "Coordinates rounds, aggregates updates, records who was excluded and why." "Python, Flower 1.39 ServerApp" {
                strategy = component "FedCostStrategy" "Custom Flower strategy; calls our own aggregation rules so exclusion information is not lost." "fedcost_flwr/strategy.py"
                rules = component "Aggregation Rules" "FedAvg (size-weighted), coordinate-wise Trimmed Mean, Krum. Each returns (new_global, info[k] = (excluded, reason))." "engine.AGG"
                dp = component "DP Accountant" "Solves the noise multiplier for a target epsilon with subsampled-Gaussian RDP." "engine.solve_noise_multiplier"
                shadow = component "Shadow Mode" "Quarantined hospital keeps training; its update is saved but not aggregated." "engine.run(shadow_clients)"
                writer = component "Contract Writer" "Writes round logs and client updates in the shared format." "contract.py"
            }
            simEngine = container "Simulation Engine (CLI)" "Same logic in pure NumPy for fast multi-seed sweeps (about 4.3 s per 50-round run on CPU)." "Python, NumPy" "Batch"
            runs = container "Run Store" "runs/{run_id}/round_t.json (telemetry, exclusion flags) and updates/r{t}_c{k}.npy (client weights)." "JSON + .npy files" "Store"

            reference = container "Reference Measurement" "Retrains all 63 non-empty coalitions (64 incl. empty) x 20 seeds; exact per-class Shapley values and leave-one-out cost." "Python, NumPy" "Batch"
            refStore = container "Reference Store" "shapley_class.npy, coalition_recall_seeds.npy, class_distribution.csv." "NumPy / CSV" "Store"
            experiments = container "Experiment Scripts" "Attack x defense x DP sweeps, two-period lifecycle, operator-rule simulation." "scripts/*.py" "Batch"

            console = container "Federation Health Console" "Per-class progress, client telemetry, exclusion / re-admission preview, defense comparison, audit report." "Python, Streamlit, Plotly" "Web" {
                runBrowser = component "Run Browser" "Lists real and synthetic runs, labels DP, shadow and partial-data runs." "app.py, console_utils.py"
                progress = component "Class Progress & Telemetry Views" "Round-by-round recall per class and per hospital; deviation card; epsilon gauge." "app.py"
                preview = component "Exclusion / Re-admission Preview" "Re-aggregates one round's saved updates with or without a hospital using the engine's rules; no retraining (warm median ~7.4 ms, cold ~0.3-0.6 s via scripts/bench_preview.py)." "preview.py"
                compare = component "Defense Comparison & Constraint Filter" "Rule x epsilon grid filtered by minimum rare-class recall and maximum epsilon." "console_utils.apply_constraints"
                audit = component "Audit Logger" "Records EXCLUDED / RETAINED / QUARANTINED / RE-ADMITTED with operator note and preview summary; CSV export." "audit_log.py"
            }
            auditStore = container "Audit Log" "runs/audit_log.json" "JSON file" "Store"

            # Level 4 (Code): Structurizr has no native code view and the hosted editor cannot fetch
            # external files, so the Python modules are modelled here and shown only in the CodeLevel view.
            codebase = container "FedCost Python Codebase" "Repository modules behind the containers above." "Python 3, NumPy, Flower 1.39, Streamlit" "Code" {
                cContract = component "contract.py" "N_CLIENTS=6, N_CLASSES=8, FEAT_DIM=1280, CLASS_NAMES. save_features / load_features, save_round, save_update / load_update." "module (shared contract)" "Code"
                cEngine = component "engine.py" "AGG = {fedavg, trimmed, krum}; agg_* (updates, sizes) -> (W, info). local_train (optional DP-SGD), solve_noise_multiplier, class_recall, run." "module" "Code"
                cStrategy = component "fedcost_flwr/strategy.py" "class FedCostStrategy(FedAvg): configure_train, aggregate_train, aggregate_evaluate." "Flower 1.39 Strategy" "Code"
                cServerApp = component "fedcost_flwr/server_app.py" "main(grid, context): rounds, attack and DP config; creates FedCostStrategy." "Flower ServerApp" "Code"
                cClientApp = component "fedcost_flwr/client_app.py" "train(message, context), evaluate(message, context): local training and per-class (correct, count)." "Flower ClientApp" "Code"
                cPreview = component "preview.py" "preview_exclusion, preview_readmission, rank_centers, aggregate_updates." "module" "Code"
                cConsoleUtils = component "console_utils.py" "deviation_card, apply_constraints, is_clean_fedavg." "module" "Code"
                cAudit = component "audit_log.py" "DECISIONS = EXCLUDED, RETAINED, QUARANTINED, RE-ADMITTED. log_decision, get_audit_df." "module" "Code"
                cApp = component "app.py" "Five-tab Streamlit console: class progress, telemetry, preview, defense comparison, audit report." "Streamlit" "Code"
            }
        }

        # System context
        operator -> fedcost "Monitors training, previews exclusion cost, records decisions"
        auditor -> fedcost "Reads the audit report"
        hospital -> fedcost "Sends model weights and per-class summaries (no images, no labels)"
        fedcost -> dataset "Uses the 6-center split for the study"
        fedcost -> backbone "Uses as frozen feature extractor"

        # Containers
        fedcost.extractor -> dataset "Reads images" "HTTPS (Hugging Face datasets)"
        fedcost.extractor -> backbone "Loads weights"
        fedcost.extractor -> fedcost.features "Writes 1280-d features"
        hospital -> fedcost.client "Hosts"
        fedcost.client -> fedcost.features "Reads local train/test features"
        fedcost.server -> fedcost.client "Sends global model and round config" "Flower Message API (simulation in prototype)"
        fedcost.client -> fedcost.server "Returns updated weights + telemetry" "Flower Message API"
        fedcost.server -> fedcost.runs "Writes round logs and client updates"
        fedcost.simEngine -> fedcost.features "Reads all centers (simulation)"
        fedcost.simEngine -> fedcost.runs "Writes round logs and client updates"
        fedcost.reference -> fedcost.features "Reads all centers"
        fedcost.reference -> fedcost.refStore "Writes Shapley / LOO ground truth"
        fedcost.experiments -> fedcost.simEngine "Runs many seeds and settings"
        fedcost.console -> fedcost.runs "Reads logs and saved updates"
        fedcost.console -> fedcost.refStore "Reads ground truth next to the preview"
        fedcost.console -> fedcost.features "Reads pooled test features (prototype only; real deployment: hospitals evaluate)"
        fedcost.console -> fedcost.simEngine "Starts a new run from the UI"
        fedcost.console -> fedcost.auditStore "Appends decisions"
        operator -> fedcost.console "Uses" "HTTPS (browser)"
        auditor -> fedcost.console "Downloads audit CSV" "HTTPS (browser)"

        # Components: server
        fedcost.server.strategy -> fedcost.server.rules "Aggregates updates with"
        fedcost.server.strategy -> fedcost.server.dp "Gets per-center noise multiplier from"
        fedcost.server.strategy -> fedcost.server.shadow "Keeps quarantined hospital out of the aggregate via"
        fedcost.server.strategy -> fedcost.server.writer "Logs round results through"
        fedcost.server.writer -> fedcost.runs "Writes"
        fedcost.server.strategy -> fedcost.client "Sends model to / receives updates from" "Flower Message API"

        # Components: client
        fedcost.client.localTrain -> fedcost.features "Reads"
        fedcost.client.telemetry -> fedcost.features "Evaluates on local test split"
        fedcost.client.attack -> fedcost.client.localTrain "Flips labels before training"
        fedcost.client.localTrain -> fedcost.server "Returns weights" "Flower Message API"
        fedcost.client.telemetry -> fedcost.server "Returns metrics" "Flower Message API"

        # Components: console
        operator -> fedcost.console.runBrowser "Selects a run"
        operator -> fedcost.console.preview "Asks: what if this hospital leaves / rejoins?"
        operator -> fedcost.console.audit "Confirms decision with a note"
        fedcost.console.runBrowser -> fedcost.runs "Lists runs"
        fedcost.console.progress -> fedcost.runs "Reads round logs"
        fedcost.console.preview -> fedcost.runs "Loads round updates"
        fedcost.console.preview -> fedcost.server.rules "Re-aggregates with the same rule as training"
        fedcost.console.preview -> fedcost.features "Evaluates both models (prototype)"
        fedcost.console.preview -> fedcost.refStore "Shows retrained ground truth alongside"
        fedcost.console.compare -> fedcost.runs "Reads final-round recall"
        fedcost.console.preview -> fedcost.console.audit "Passes preview summary"
        fedcost.console.audit -> fedcost.auditStore "Appends"
        # Code level
        fedcost.codebase.cServerApp -> fedcost.codebase.cStrategy "Creates"
        fedcost.codebase.cStrategy -> fedcost.codebase.cEngine "Aggregates via engine.AGG"
        fedcost.codebase.cStrategy -> fedcost.codebase.cContract "Writes rounds and updates"
        fedcost.codebase.cClientApp -> fedcost.codebase.cEngine "local_train, class_recall"
        fedcost.codebase.cClientApp -> fedcost.codebase.cContract "load_features"
        fedcost.codebase.cEngine -> fedcost.codebase.cContract "Writes rounds and updates"
        fedcost.codebase.cPreview -> fedcost.codebase.cEngine "Re-aggregates via engine.AGG"
        fedcost.codebase.cPreview -> fedcost.codebase.cContract "load_update"
        fedcost.codebase.cApp -> fedcost.codebase.cPreview "Calls"
        fedcost.codebase.cApp -> fedcost.codebase.cConsoleUtils "Calls"
        fedcost.codebase.cApp -> fedcost.codebase.cAudit "Records decisions"
        fedcost.codebase.cApp -> fedcost.codebase.cContract "Reads runs"
    }

    views {
        systemContext fedcost "SystemContext" {
            include *
            autoLayout lr
            description "Level 1: who uses FedCost and what it depends on."
        }

        container fedcost "Containers" {
            include *
            exclude fedcost.codebase
            autoLayout lr
            description "Level 2: deployable / runnable parts and data stores."
        }

        component fedcost.server "ServerComponents" {
            include *
            autoLayout lr
            description "Level 3: Federation Server."
        }

        component fedcost.console "ConsoleComponents" {
            include *
            autoLayout lr
            description "Level 3: Federation Health Console."
        }

        component fedcost.client "ClientComponents" {
            include *
            autoLayout lr
            description "Level 3: Hospital Client."
        }

        dynamic fedcost "ExclusionDecision" "One exclusion decision, from training round to audit record." {
            fedcost.server -> fedcost.client "Send global model"
            fedcost.client -> fedcost.server "Return weights + per-class telemetry"
            fedcost.server -> fedcost.runs "Store updates and exclusion flags"
            operator -> fedcost.console "Open run, ask for exclusion preview"
            fedcost.console -> fedcost.runs "Load this round's updates, re-aggregate without the hospital"
            fedcost.console -> fedcost.refStore "Show retrained reference next to the preview"
            fedcost.console -> fedcost.auditStore "Record EXCLUDED / RETAINED / RE-ADMITTED with note"
            autoLayout lr
        }

        component fedcost.codebase "CodeLevel" {
            include *
            autoLayout tb
            description "Level 4: Code - Python modules and the shared contract."
        }

        styles {
            element "Person" {
                shape Person
                background #08427B
                color #ffffff
            }
            element "Software System" {
                background #1168BD
                color #ffffff
            }
            element "External" {
                background #999999
                color #ffffff
            }
            element "Container" {
                background #438DD5
                color #ffffff
            }
            element "Component" {
                background #85BBF0
                color #000000
            }
            element "Store" {
                shape Cylinder
            }
            element "Batch" {
                shape RoundedBox
            }
            element "Code" {
                background #DDEBF7
                color #000000
                shape Component
            }
            element "Web" {
                shape WebBrowser
            }
        }
    }
}
