Repository structure:
```text
VisforAI26_Bumblebee/
│
├── ai-interactions/                  
│   ├── phase2_ai_interaction_log.md    # Phase2 AI interactions, Done by Mykhailo and Olha      
│   ├── phase1_ai_interaction_log.md    # Phase1 AI interactions, Done by Ivanna 
│   └── all other files                 # Phase1 AI interactions, Done by Günter
│
├── data/          
│   └── all provided files              # embeddings created during Phase 1 by no AI pair 
│
├── scr/             
│   ├── ai_pair Ivanna Pshenychna/      # Phase1, AI pair, results by Ivanna
│   │   └── all provided files
│   └── all other files                 # code used in Phase1 by no-ai pair
│    
├── README.md
├── AIforVis26_Bumblebee.pdf            # slides for final submission 
├── ai_reflection_final.md              # final overall reflection
├── ai_reflection_midpoint.md           # Phase 1 ai reflection by AI-pair 
├── team-info.json
├── workload.json
├── visualisations.ipynb / .html        # Most interesting visualisations from Phase 1 of no-AI pair
├── visualisations_phase2.ipynb         # Most interesting visualisations from Phase 1+2 of AI pair
├── explorable_xplique_interpreto.html  # Phase 2 results/visualisations withe xplique and interpreto by no-ai pair (by Günter)
└── all other files                     # Phase 1 results/visualisations by no-ai pair


```


Phase I:

    No AI Pair:
        Mykhailo Barabash k12232091
        Olha Yehorova k12140598
    AI Pair:
        Ivanna Pshenychna k12148365
        Günter Platzer k8326299

Phase II:

    No AI Pair:
        Ivanna Pshenychna k12148365
        Günter Platzer k8326299
    AI Pair:
        Mykhailo Barabash k12232091
        Olha Yehorova k12140598

Our task: 
CLIP prompt sensitivity: 
we attempted to investigate how does the wording of text prompt change CLIP's prediction. 
In Phase I, we give CLIP the same CIFAR-100 images with different sets of text prompts and visualise where predictions change, across categories and prompt types. For example we compared model's prediction under a simple baseline prompt “a photo of a dog” with its predictions under reworded prompts like “an image depicting a dog”.

Model: CLIP https://huggingface.co/docs/transformers/en/model_doc/clip

Dataset: CIFAR-100 https://cave.cs.toronto.edu/kriz/cifar.html

Final Video : https://drive.google.com/file/d/1v-VT4C-gVka8lE0ErveMxP457RMc-S-8/view

