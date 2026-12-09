# Reflection on the Influence of AI Across Both Phases

## 1. Did the two pairs formulate different questions or pursue different investigative directions?

### Phase 1
- Both teams pursued the same general direction: investigating how and which text prompts influence the predictions of the CLIP model.
- As a result, the AI-assisted team achieved more or less similar findings to the human-only team, but:
  - Investigated a broader range of prompts (13 instead of 5).
  - Developed more extensive visualizations.
  - Expanded the analysis of the original research question.

### Phase 2
- Two pairs pursued different directions in this phase.
- Humman-only pair investigated image features and image/text parts that affect predictions.
- AI-assisted pair investigated embeddings produced from images and texts.

### a. Did AI suggest questions or directions that the human-only pair did not consider?
- **Phase 1:** AI helped expand the existing idea and broaden the analysis.
- **Phase 2:** AI was used more for brainstorming and understanding CLIP's internal mechanisms to identify potential research questions.
  - Some suggestions were interesting and useful, but they still required refinement and evaluation by the human team.

### b. Did the human-only pair pursue interesting directions that the AI pair overlooked?
- **Phase 2:** human-only used masking of image parts and words to find relevant parts of images and texts.

---

## 2. How did the visualization designs developed by the two pairs differ?

- In both phases, visualisations made with AI assistance tend to have more details and decorative elements: labels, highlights, grids.

### a. Did AI facilitate the exploration of design alternatives, implementation, or refinement?
- Although AI sometimes went off track, it helped us implement ideas (or quickly try and reject them) much faster.
- It allowed us to experiment with different visualization approaches before deciding which ones were actually useful.

### b. Were there inappropriate visualization suggestions or implementation issues introduced by AI?
- Some of the suggested visualizations were rather unusual, especially when AI started introducing random or insufficiently justified variables.
- For example, it suggested introducing a threshold for k-NN image classification when attempting to investigate whether incorrect CLIP classifications were driven by the image encoder.
- Nevertheless, some of these ideas were still useful and, with human refinement, could be developed into reasonable visualizations.

---

## 3. Did both pairs reach similar findings?

- Both pairs discovered more or less similar patterns. In Phase 2 AI pair was consentrated on general, broader picture and human pair took a smaller set to work with.  

### a. Did either pair discover findings that the other pair overlooked?


### b. Did AI contribute to any misinterpretations?
- ...

---

## 4. How did you collaborate with AI?

*This is the main reflection and should be discussed in detail, although some aspects can also be clarified during the presentation.*

### How AI was used in Phase 2

We mainly used AI in four ways:

1. **Brainstorming research ideas**
   - We tried to understand CLIP's internal mechanisms better to identify possible research questions and determine which ones would best fit our project.

2. **Drafting and testing visualization ideas**
   - We used AI to quickly create initial versions of visualizations to evaluate whether our ideas would work and whether the results could be meaningfully presented visually.
   - This was particularly useful because we had a large image dataset and needed to be selective about which images and classes to investigate.

3. **Implementation**
   - We provided AI with specific, well-defined tasks and used it as an implementation tool.

4. **Refinement**
   - We used AI to improve and refine existing visualization ideas and their implementations.

### General experience with AI
- Free versions of LLMs, such as Claude and ChatGPT, struggled to implement more complex visualizations or suggest sufficiently developed ideas from scratch (often suggesting basic visualizations such as bar charts and scatterplots).
- They frequently introduced arbitrary or unexplained statistics and measurements that did not fit our research questions or that we could not properly interpret and explain.
- Nevertheless, with a human in the loop, AI helped us achieve results that would have been considerably more difficult and time-consuming to produce independently.

### a. At which stages of the process was AI most helpful or least helpful, and why?
- AI was helpfull implemeting the simple ideas quickly. It help generate ideas , and see which ideas wouldn't work out. It annoyed us sometimes by providing additional "features" to the vis that were not asked for and were incorrect/unnesesary.  

### b. Where was human intervention particularly important, and why?
- Human in the loop was always important. Expesially when LLM was starting to work in another direction and you had to put it back on track.

### c. How did your way of working with AI evolve throughout the process, and what best practices did you discover?
- I wouldn't say that our way evolve anyhow. We had a simple strategy: write direct, concrete prompts, analize results, corect, and in case needed ask another LLm for second opinion. 

---

## 5. Examples supporting the reflection
