# Monetary Policy Navigator

Ask questions about central bank speeches in plain English and get short answers that cite the speaker and date.

## What it does

The app searches **20,365 speeches** from the Bank for International Settlements (BIS) speech archive, covering **September 1996 to December 2025**.

Each answer cites its sources, for example *(Draghi, 2014-09-11)*. The speeches used are listed under the answer.

## How it works

The app is a retrieval-augmented generation (RAG) pipeline: it first finds the relevant speeches, then asks a language model to answer using only those speeches.

1. **Understand the question.** The app finds the years, central banks and speakers mentioned in the question. It uses rules for years and banks, and fuzzy name matching for speakers.
2. **Route.** Seven fixed rules decide what kind of question it is, for example one year, two years compared, or one speaker.
3. **Plan the search.** Each kind of question gets its own number of sources and its own filters.
4. **Filtered retrieval.** The app searches a Pinecone vector database of 101,732 text chunks, filtering by bank, year and speaker. A comparison question gets a separate search for each bank and year, so every part of the question is covered.
5. **Build the prompt.** Each kind of question has its own prompt template. All templates share the same rules: answer directly, use only the speeches provided, and cite the speaker and date.
6. **Answer.** Gemini writes the answer, and the app shows it with its sources.

## Testing

I tested retrieval with a fixed set of questions and checked the returned speeches by hand.

| Check | Before | After |
|---|---|---|
| Sources come from the year asked about | 2 of 12 | 12 of 12 |
| Central bank named in the question is recognised | – | 6 of 6 |

## License

MIT. See [LICENSE](LICENSE).
