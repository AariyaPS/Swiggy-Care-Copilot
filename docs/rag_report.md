# RAG Policy Retrieval and Answering Report

## 1. Objective

Build a retrieval-augmented policy question-answering system using
section-based chunks, fixed-size chunks, MiniLM embeddings, cosine
similarity, and a deterministic mock language model.

## 2. Policy Dataset and Chunking

- Source: `data/raw/policies.md`
- Policy sections: 12
- Section-based chunks: 12
- Fixed-size chunks: 15
- Fixed chunk size: 200 characters
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Embedding dimensions: 384

Section-based chunking preserves complete policy sections.
Fixed-size chunking divides the document into character-based segments.

## 3. Embedding and Similarity Validation

- Similarity metric: cosine similarity
- Validation compared manual cosine similarity against scikit-learn.
- Validation tolerance: 0.000001
- Maximum absolute difference: 0.000000596046
- Result: PASS

## 4. Retrieval Evaluation

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section-based semantic | 1.000 | 1.000 |
| Fixed-size semantic | 0.333 | 0.667 |
| Keyword baseline | 0.833 | 0.917 |

Section-based semantic retrieval performed best because complete
policy sections preserve relevant context.

## 5. Question Answering Evaluation

- Total questions: 15
- In-scope questions: 12
- Correct in-scope answers: 12
- Out-of-scope questions: 3
- Correct out-of-scope refusals: 3

| Question | Expected policy | Retrieved policy | Refused |
|---|---|---|---|
| What compensation do I get if my order is 30 minutes late? | P01 | P01 | False |
| What compensation applies when my order is 60 minutes late? | P01 | P01 | False |
| How long does a UPI refund take? | P02 | P02 | False |
| How do I report a missing item? | P03 | P03 | False |
| What is the refund policy for poor food quality? | P04 | P04 | False |
| What happens if payment is deducted but the order is not confirmed? | P05 | P05 | False |
| Can I pay by cash for an order above 2000 rupees? | P06 | P06 | False |
| Can I cancel after the restaurant accepts my order? | P07 | P07 | False |
| Can I apply two promotional codes? | P08 | P08 | False |
| How can I change my registered mobile number? | P09 | P09 | False |
| What should I do if the app keeps crashing? | P10 | P10 | False |
| What benefits do Gold members receive? | P11 | P11 | False |
| Can Swiggy book international flight tickets? | None | None | True |
| How can I pay my electricity bill? | None | None | True |
| What will the weather be tomorrow? | None | None | True |

## 6. Out-of-Scope Refusal

- Similarity threshold: 0.3
- Questions below the threshold are refused.
- Refusal message: `No policy found for this question.`

## 7. Limitations

- The mock LLM is deterministic and does not generate novel language.
- It returns content from the first retrieved policy section.
- Retrieval quality depends on policy wording and embedding similarity.
- The similarity threshold requires validation on more questions.
- The evaluation dataset is small and synthetic.

## 8. Conclusion

Section-based semantic retrieval achieved perfect Hit@1 and Hit@3
on the 12 policy evaluation questions. All 12 in-scope answer tests
retrieved the expected policy, and all 3 out-of-scope questions
were refused correctly.
