/**
 * The example the welcome tour shows for whichever level is picked. Each string is copied word for
 * word from the opening of "The big picture" in the Next-token prediction lab (content/simple.mdx,
 * content/plain.mdx and content/standard.mdx), so the example is true to what the learner will
 * actually read. `onboarding-sample.test.ts` fails if any of them stops appearing in its source file;
 * update the strings here when that happens.
 */
export const ONBOARDING_SAMPLE = {
  moduleSlug: "next-token-prediction",
  moduleTitle: "Next-token prediction",
  section: "The big picture",
  simple:
    "A chatbot builds every reply one small piece at a time. The program behind it is called a **language model**. Before each piece, it works out the odds for every piece that could come next.",
  plain:
    "Every reply a chatbot writes is built one small piece at a time. Before each piece, the program behind the chatbot, called a **language model**, works out the odds for every piece that could come next.",
  standard:
    "This module is about the step a text-generating language model repeats: from the tokens so far, compute a probability for each possible next token, draw one, append it, and run again.",
} as const;
