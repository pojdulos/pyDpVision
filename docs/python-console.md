# Integrated Python Console

Open the console from **Window > Python Console**. It appears as a dock at the
bottom of the main window and can be moved, resized, hidden, or reopened from the
same menu. Its variables and command history remain available while it is
hidden.

The console runs trusted Python code inside the pyDpVision application process.
Commands can access the application and the same live scene objects as the GUI.
The initial namespace contains:

- `AP`: the pyDpVision application context singleton.
- `dpVision`: the imported `dpVision` package.
- `np`: NumPy.
- `scene()`: the live list of root objects in `AP.mainWin.workspace.m_data`.
  It does not recursively traverse children.
- `selected()`: live object instances currently selected in the workspace tree.
- `current()`: the current object in the workspace, or `None`.
- `checked()`: live scene objects whose independent workspace checkboxes are
  checked, traversed in deterministic root-first depth-first scene order.
  Checked descendants are included even when their parent is unchecked;
  unchecked descendants are not inferred from a checked parent.
- `console_help()`: show this concise usage and safety information in the console.

These helpers read application state when called, so later commands see changes
to the selection and workspace. They do not create detached geometry copies.
Objects added with `AP.addObject()` use the host workspace and update its tree
and views through the normal application mechanism.

## Running Python files

Use **Run Script...** to select a `.py` file. **Run Last** rereads the most
recently selected file from disk, so saved external edits are used immediately.
The same operation is available as `run(path)` in the console:

```python
run("D:/scripts/test_splitting.py")
print(ra.report)
```

Scripts execute as complete source files in the existing persistent namespace.
They can use `AP`, `dpVision`, `np`, `scene()`, `selected()`, `current()`,
`checked()`, and variables and imports already created by console commands. New
variables, functions and imports remain available afterward. The file is reread
on each execution and supports Python encoding declarations and Unicode paths. During
execution, `__file__` is the selected file's absolute path and `__name__` is
temporarily set to `"__main__"`; the prior values are restored even after an
error. Compilation uses that filename, so syntax and runtime tracebacks point
to the script and line. File, decoding, syntax and runtime errors appear in the
console, which remains usable afterward. Script execution is rejected while an
interactive compound statement is incomplete or another command/script is
running. The runner restores its temporary globals and output redirection; it
does not change the process working directory, `sys.path`, or `sys.argv`.

## Entering commands

Press Enter to execute and remove the first logical line in the input editor,
regardless of the cursor position. The console uses Python's interactive
execution rules; an incomplete suite keeps a `...` continuation prompt.
Shift+Enter inserts a newline. Ctrl+Enter submits the editor's lines in order.
A multiline compound statement submitted with Ctrl+Enter may need a terminating
blank line to finish the suite. Up and Down recall command history, and the
input supports ordinary text editing, selection, copy and paste. Variables and
imports persist until the application exits. Clear Output clears only visible
text, not variables or history.

The accepted input behavior follows the console's command-oriented model. A
future optional editor-oriented mode could make Enter insert a newline and use
Ctrl+Enter to execute the buffer.

The output and input areas share a vertical splitter above the button row. Drag
its handle to resize either area; both retain minimum heights. The split sizes
are saved through the application's existing `QSettings` instance and restored
in later sessions.

A `run(path)` call included in a compound statement executes when the complete
statement is submitted. Requests through **Run Script...** and **Run Last** are
rejected while the interactive statement is incomplete.

Expressions display their result. `print()` output, syntax errors and runtime
tracebacks appear in the output area. Standard output and error are redirected
process-wide while one console command runs and are restored afterward. Other
threads that write to process output during that brief interval may also be
captured.

## Examples

```python
2 + 2
print("Hello from pyDpVision")
from dpVision.meshops import intersect_mesh_plane
mesh = selected()[0]
result = intersect_mesh_plane(mesh, origin=[0, 0, 0], normal=[0, 0, 1])
len(result.contours)
from dpVision import AnnotationPath
path = AnnotationPath([[0, 0, 0], [1, 0, 0]])
AP.addObject(path)
```

The console is a developer tool, not a sandbox. It can read and modify files,
call application APIs, and execute arbitrary code with the permissions of the
running process. Commands and scripts execute synchronously on the GUI thread.
Expensive Python code can temporarily block the interface. There is no remote
command endpoint, background executor, debugger, or persistent script storage.

## Script examples

Save the following as a Python file and run it using **Run Script...**:

```python
objects = selected()
print([type(obj).__name__ for obj in objects])
```

## Manual check in a running application

1. Choose **Window > Python Console**.
2. Enter `2 + 2` and press Enter. Then enter `print("console ready")` and press
   Enter.
3. Run `from dpVision.meshops import intersect_mesh_plane`.
4. Highlight one Mesh and run `objects = selected()`. Check a different nested
   object and confirm `checked()` returns it independently of the highlight.
5. Run `path = dpVision.AnnotationPath([[0, 0, 0], [1, 0, 0]])` and
   `AP.addObject(path)`. Confirm the path appears in the workspace and scene.
6. Hide the dock from the menu, reopen it, and evaluate `path`.
7. Use **Run Script...** on a locally saved example script, then
   evaluate a variable created by the script. Edit and save the file, click
   **Run Last**, and confirm the updated value appears.
8. Enter `if True:` without completing the block and verify **Run Last** reports
   that the pending command must finish. Complete it with a blank line.
9. Submit a complete compound statement containing `run("D:/scripts/test.py")`
   and confirm it runs when the terminating blank line is entered.
10. Run `1 / 0`, confirm the traceback appears, then run `3 * 3` to confirm the
   console continues to accept commands. Confirm Ctrl+Enter executes editor
   lines sequentially; a compound suite may need a final blank line.
11. Drag the splitter between output and input. Confirm both areas retain a
    usable minimum height, the buttons remain below them, and hiding/reopening
    the dock preserves the chosen split. Restart the application and confirm
    the saved split is restored.
