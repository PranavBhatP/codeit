# Phase-1 proposals

1. A `Completion` contains all the information returned from the server. These fields are parsed and given to the Step record which keeps track of the actions of the LLM in the harness.
    - The tool result and all the token data comes from the server.
    - The wall clock time is handled by the harness and the tokens per second can also be computed by the harness.

2. I am not sure, I was thinking of using only an Ollama backend for the initial project and then extend to a vLLM backend?

3. Upon timeout, `comp lete()` must return the appropriate trace reflecting the timeout event, same goes with the rest of the cases.

4. Each of the action can be represented as a class with a member function representing the actual code which the action can perform. As for the fields, I leave you to decide it.
5. You represent one of the five actions using the object of the class and the JSON schema has a clear shape for the decoder using a helper function which returns the class schema.
6. yes we let the model explain its reasoning if it can produce a reasoning trace as part of its inference capabilities. It will cost more in tokens and we can buy more correctness for the cost of the reasoning effort.

7. 8. 9. skip, you can make the decisions

10. a prompt version details the current version of the prompt from the beginning of the loop. I am not sure about answering the rest of the question.

11. I will bring up the ollama backend first, since it's the easiest to setup and the best one for my use case (desktop local models). I will measure the tokens/sec and the gpu usage to see if the workflow has adequate GPU access without offloading to the CPU.

12. not sure.

13. not sure.