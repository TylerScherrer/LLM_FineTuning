# Documentation Generator Pseudocode
## Main Components
'''
PROGRAM DocumentationGenerator
CONFIG:
API_ENDPOINT = "server location for LLM"
MODEL = "lightweight code-focused model"
FUNCTION Main()
SaveExamplePrompt()
// Two usage options:
// Option 1: Document an entire Python file
file_documentation = DocumentPythonFile("file_path", "output_directory")
// Option 2: Document Python code as a string
code_documentation = DocumentPythonCode("code_string", "output_directory")
RETURN
END FUNCTION

FUNCTION DocumentPythonFile(file_path, output_directory)
IF file does not exist THEN
Print error message
RETURN empty list
END IF
Create output_directory if it doesn't exist
functions_list = ExtractFunctions(file_path)
IF functions_list is empty THEN
Print "No functions found"
RETURN empty list
END IF
Print "Found X functions in file"
output_files = empty list
FOR EACH function_code IN functions_list
Print "Processing function X/Y"
prompt = CreateDocumentationPrompt(function_code)
Print "Generating documentation..."
documentation = GenerateDocumentation(prompt)
output_file = SaveDocumentation(function_code, documentation,
output_directory)
Add output_file to output_files
Print "Documentation saved to output_file"
END FOR
RETURN output_files
END FUNCTION

FUNCTION DocumentPythonCode(code_string, output_directory)
// Similar to DocumentPythonFile but starts with code string instead of
file
Create output_directory if it doesn't exist
functions_list = ExtractFunctionsFromCode(code_string)
// Rest follows same pattern as DocumentPythonFile
// Process each function, generate documentation, save results
END FUNCTION

FUNCTION ExtractFunctions(file_path)
Open and read file
functions = empty list
current_function = empty list
in_function = false
FOR EACH line IN file
IF line starts with "def " AND not in_function THEN
in_function = true
Add line to current_function
ELSE IF in_function THEN
Add line to current_function
IF line is empty AND current_function has content AND line doesn't
start with space THEN
// End of function detected
Add joined current_function to functions
Reset current_function to empty
in_function = false
END IF
END IF
END FOR
// Add last function if file ends while in a function
IF current_function not empty THEN
Add joined current_function to functions
END IF
RETURN functions
END FUNCTION

FUNCTION ExtractFunctionsFromCode(code)
// Similar to ExtractFunctions but processes a string instead of file
// Uses same algorithm to identify function boundaries
END FUNCTION
FUNCTION CreateDocumentationPrompt(code)
system_message = {
"role": "system",
"content": "You are an expert Python developer specializing in code
documentation..."
}
user_message = {
"role": "user",
"content": "Generate comprehensive documentation for this Python code:
[code]"
}
conversation = [system_message, user_message]
RETURN JSON string of conversation
END FUNCTION
FUNCTION GenerateDocumentation(prompt, temperature=0.2)
request_data = {
"model": MODEL,
"prompt": prompt,
"stream": false,
"temperature": temperature
}
TRY
Send POST request to API_ENDPOINT with request_data
IF response status is 200 THEN
RETURN extracted response text
ELSE
RETURN error message
END IF
CATCH exception
RETURN error message
END TRY
END FUNCTION

FUNCTION SaveDocumentation(code, documentation, output_directory)
TRY
Extract function name from code
CATCH extraction error
Generate fallback function name using hash
END TRY
filename = output_directory + function_name + "_documentation.md"

Write to file:
- Markdown header
- Original code section with code formatting
- Generated documentation section
- Prompt used section (for educational purposes)
RETURN filename
END FUNCTION
FUNCTION SaveExamplePrompt(output_file)
example_code = simple fibonacci function
prompt = CreateDocumentationPrompt(example_code)
Write formatted JSON prompt to output_file
Print confirmation message
RETURN output_file
END FUNCTION
END PROGRAM
```

## Key Workflow
1. **Input:** Either a Python file or Python code as a string
2. **Process:**
- Extract individual functions from the input
- For each function:
- Create a role-based prompt for an LLM
- Send the prompt to a local LLM (Ollama)
- Receive generated documentation
- Save documentation to a Markdown file
3. **Output:** Markdown files containing:
- Original function code
- Generated documentation
- The prompt used (for educational purposes)

## Key Concepts:
1. **Function Extraction:** The algorithm that identifies where Python functions
begin and end
2. **Role-Based Prompting:** How the system creates structured prompts with system
and user roles
3. **API Integration:** How the code connects to a local LLM server (Ollama)
4. **Documentation Format:** The structure of the generated Markdown documentation## Key Concepts:
1. **Function Extraction:** The algorithm that identifies where Python functions
begin and end
2. **Role-Based Prompting:** How the system creates structured prompts with system
and user roles
3. **API Integration:** How the code connects to a local LLM server (Ollama)
'''