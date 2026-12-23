# Final presentation: speaker notes

`268446T-final-presentation.pptx`: 17 slides; the demo video is embedded on slide 4. The notes below are also in the notes pane of each slide.

**Slide 1 - Title** (39 words)

I am the founder of Lamaa World, a toy retailer in Sri Lanka. This project takes a problem from my own business: customers asking what to buy for their child, answered by small language models on one affordable machine.

**Slide 2 - The problem and the vision** (41 words)

Customers message us on WhatsApp, mostly in Singlish, and my staff type over five thousand replies a month. The vision is one assistant behind every channel, online and in our showrooms, connected through n8n. This project proves it on WhatsApp first.

**Slide 3 - The idea and the research questions** (38 words)

A cloud chatbot costs a fee per message, sends customer messages abroad, and nothing checks its claims. My idea: small models do only the language work, and ordinary code does the rest. Six research questions make this measurable.

**Slide 4 - Demo** (125 words)

Here is the working system, running on the benchmark hardware. A parent writes an English request. The reader turns it into a form, search and filters find three toys, and my fine-tuned writer gives each reason with its evidence. Follow-up questions are answered from the catalogue, and a short fragment, such as a new budget, keeps the child's age and the topic. The panel shows how the answer was made, with no cloud token. Next come Singlish, Sinhala and mixed script: each is answered in the customer's own language, with listed facts and the original review quote. A question about the toy itself is answered from its facts. Finally, when no age is given, the assistant asks first, and store questions go to the team.

**Slide 5 - WhatsApp data engineering** (39 words)

I started with our real WhatsApp exports: parsed, cleaned and anonymised. Customers write in Latin letters, in fragments of about three words, and mostly ask store questions. So the assistant must hold a conversation, and route store questions separately.

**Slide 6 - What WhatsApp lacks** (39 words)

But the messages lack what a recommender needs. Complete buying requests are rare, because details come in calls and voice notes, and there are no reviews. I modelled those missing aspects, with the Amazon review dataset as the pattern.

**Slide 7 - Amazon data, training and test sets** (34 words)

For scale, I engineered the Amazon toy reviews down to thirty four thousand products. Training data came by distillation from a large model, offline. Test sets were annotated twice and frozen before any run.

**Slide 8 - System design** (38 words)

Three principles: language models do only the language work, every answer is traceable to evidence, and every component fails safely. A reader fills a form, search and filters pick the toys, and a writer explains behind a guard.

**Slide 9 - Models and fine-tuning** (32 words)

The readers and the writer are small open models, fine-tuned with LoRA on one twenty four gigabyte machine. Settings stayed the same for every reader, and adoption rules were fixed in advance.

**Slide 10 - The working chat system** (40 words)

The chat is a web page, a chat service and a model server, started by one script with a hardware safety check. In the system test every request was answered, and sixty two of sixty three conversation turns were correct.

**Slide 11 - Evaluation and iterations** (24 words)

I compared six approaches with confidence intervals, over eleven rounds, one change at a time. My own rules rejected my own work three times.

**Slide 12 - Results in English** (38 words)

On unseen English requests each step adds quality: keyword search, rules, then my fine-tuned reader, close to the cloud model at no fee. The same model prompted without training ranks as well, but needs twelve times the tokens.

**Slide 13 - Trust** (34 words)

Trust was the hardest part. Filtering whole answers failed. Fine-tuning the writer helped, but missed my limit, so I rejected it. Quote repair, a sentence-level guard, brought unsupported claims under one in a hundred.

**Slide 14 - Local languages** (39 words)

In Singlish and Sinhala, translated training data was not enough. Requests written from scratch, guided by the WhatsApp language profile, let a much smaller reader beat the larger one on a fresh test set. Sinhala script is still behind.

**Slide 15 - Gained over a cloud LLM** (36 words)

Against a cloud model I give up a little ranking in English, more in Sinhala script, and some constraint errors. I gain checked answers, no fee, a shorter wait, and messages that never leave the business.

**Slide 16 - Limitations and judgement** (40 words)

The limits: test requests and labels were produced by models and checked, a misread age is not caught, and Sinhala script is behind. Everything is reproducible from the public repository: pinned models, fixed seeds, and a checklist in the report.

**Slide 17 - Conclusion** (40 words)

To conclude: in these tests, small models on one affordable machine handle this problem. The assistant at the centre of the vision now exists. Next: real requests with hand labels, a WhatsApp pilot through n8n, then the showrooms. Thank you.
