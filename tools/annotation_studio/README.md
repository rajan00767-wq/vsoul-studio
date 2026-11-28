# VSoul Annotation Studio

Start the local server from PowerShell.

```powershell
Set-Location C:\AI\vsoul-studio
.\.venv\Scripts\python.exe -m tools.annotation_studio.server
```

Open [Annotation Studio](http://127.0.0.1:8011). It loads the original PA_04 photograph at 1199 × 1312 and opens a blank session on first use.

- Select a class. Click to place polygon vertices, press **Enter** to finish, and press **Esc** to cancel. Draw another polygon for each disconnected region.
- Choose **Edit vertices** and drag the handles for the active class. To cut a hole, enable **Hole mode** and draw a ring inside an existing polygon.
- Use **Brush** to paint and **Eraser** to clear the active class. **Undo** and **Redo** also work after vertex moves and strokes.
- Scroll to zoom, hold **Space** and drag to pan, or drag with the middle mouse button. Use **Fit**, **100%**, and the overlay opacity slider to review edges.
- Use **Save** to resume in the same workspace and **Export masks** to write native-resolution PNG masks, a manifest, and editable `polygons.json` with source-space vertices and brush strokes.

The session and export live under `outputs/production_acceptance/pa04_v13_3_13/annotation_studio/`. This location keeps the earlier synthetic rehearsal intact. Exports are provisional and for evaluation only.
