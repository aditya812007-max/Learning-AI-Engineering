I'm trying to make a multi-agent system and a single-agent system. 
So let's first focus on single agent system. This will have two tools. One would be web search, which it will do with Tavily, and the other one will be calculator, and it will use only one LLM of Groq
The maximum number of tool call should be limited to five attempts, and there should be one ask LLM function and let the LM decide which tool to call for the query
Then make all of this into a multi-ager system with three ask random functions. The first one would be ask manager LLM. This will decide which helper LLM to choose. Second one will be ask LLM search. This will be used for web search with the search tool and the third one will be as LLM math for calculation. This will use calculator tool
The role of each ask LLM of the three will be given in the system prompt
And let the manager LLM keep track of responses from the helper LLM in a notes.markdown file
At last we will compare all the systems with respect to which system use more tokens
for test cases, prepare a complex query which will be involving web search and calculator, and let the tools be called more than once if required
Now, ask me if you have any doubt