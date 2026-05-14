Mental-health concerns such as depression, ADHD,
PTSD, OCD, and emotional imbalance have become increasingly
common, and many people still lack easy access to early support
or professional guidance. While several mental-health chatbots
exist today, most of them run on cloud servers, where users must
share personal thoughts and feelings — a major privacy barrier.
To address this, we introduce MindCheck AI, a multilingual
Retrieval-Augmented Chatbot that provides early-stage emo
tional assistance while keeping all processing completely local
to the user’s device. The system uses the intfloat/multilingual-e5
base model to convert text into sentence embeddings , retrieves
relevant knowledge through an OpenSearch HNSW vector index, and generates empathetic responses without relying on
internet-based APIs.
We compiled and cleaned a dataset of nearly 150k mental
health-related Reddit posts [8] to build the retrieval base. Initial
testing shows that MindCheck AI responds quickly, retrieves con
text with high relevance, and remains lightweight enough to run
smoothly on consumer hardware. Our work demonstrates that
privacy-focused mental-health chatbots can be both supportive
and technically efficient, opening a path toward safer and more
accessible well-being tools.
Index Terms—Mental Health, RAG, Chatbot, Multilingual
Embeddings, OpenSearch, Local AI, Privacy-Preserving NLP
