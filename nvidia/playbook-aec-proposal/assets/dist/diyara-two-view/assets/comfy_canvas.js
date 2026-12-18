(async function showPresentationGraph(graph, title) {
    const {app} = await import('/scripts/app.js');
    const {api} = await import('/scripts/api.js');
    const flows = app.extensionManager.workflow;
    const expected = Object.entries(graph);
    const images = expected.filter(([, node]) => node.class_type === 'LoadImage');
    const response = await api.fetchApi('/object_info/LoadImage', {cache: 'no-store'});
    if (!response.ok) throw Error('Cannot read ComfyUI image input choices: HTTP ' + response.status);
    const {LoadImage} = await response.json();
    const spec = LoadImage.input.required.image;
    const files = Array.isArray(spec[0]) ? spec[0] : spec[1]?.options;
    const missing = images.filter(([, node]) => !files?.includes(node.inputs.image));
    if (missing.length) throw Error('Missing uploaded image files: ' + missing.map(([id, node]) => id + ' ' + node.inputs.image).join(', '));

    // Uploads arrived through the API after Edge opened. Register the actual server
    // choices before creating widgets so native missing-media validation sees them.
    await app.registerNodeDef('LoadImage', LoadImage);

    function matches(nodes) {
        if (!nodes || nodes.length !== expected.length) return false;
        const byId = new Map(nodes.map(node => [String(node.id), node]));
        return expected.every(([id, spec]) => {
            const node = byId.get(id);
            return node?.type === spec.class_type && (!node.title || !spec._meta?.title || node.title === spec._meta.title);
        });
    }
    function managed(flow) {
        const name = flow.path.split('/').pop().replace(/\.json$/i, '').replace(/ \(\d+\)$/, '');
        return flow.isTemporary && !flow.isModified && name === title && matches(flow.activeState?.nodes);
    }

    const previous = flows.openWorkflows.filter(managed);
    const target = previous.find(flow => flow.path === flows.activeWorkflow?.path) || previous[0];
    await app.loadApiJson(graph, target || title);
    const flow = flows.activeWorkflow;
    // The API importer builds LiteGraph nodes. The normal editor loader also
    // validates required media and updates Workflow Overview for this tab.
    await app.loadGraphData(app.graph.serialize(), true, true, flow);
    if (!matches(app.graph.serialize().nodes)) throw Error('Visible node IDs, types or titles differ from the submitted graph');
    for (const [id, spec] of images) {
        const node = app.graph.getNodeById(Number(id));
        const widget = node?.widgets?.find(w => w.name === 'image');
        let options = widget?.options?.values;
        if (typeof options === 'function') options = options.call(widget);
        if (widget?.value !== spec.inputs.image || !Array.isArray(options) || !options.includes(spec.inputs.image)) {
            throw Error('Image selector does not resolve the uploaded file on node ' + id + ': ' + spec.inputs.image);
        }
    }
    const warnings = flows.activeWorkflow?.pendingWarnings;
    const mediaWarnings = warnings?.missingMediaCandidates || [];
    if (mediaWarnings.length) throw Error('ComfyUI reports missing media: ' + JSON.stringify(mediaWarnings.map(w => [w.nodeId, w.name])));
    if (warnings?.missingNodeTypes?.length || warnings?.missingModelCandidates?.some(c => c.isMissing === true)) {
        throw Error('ComfyUI reports missing nodes or models on the visible graph');
    }
    let closed = 0;
    for (const old of previous) {
        if (old.path !== flows.activeWorkflow.path && managed(old)) {
            await flows.closeWorkflow(old);
            closed++;
        }
    }
    app.canvas.setDirty?.(true, true);
    return {client: api.clientId, nodes: expected.length, image_nodes: images.length,
        distinct_images: new Set(images.map(([, node]) => node.inputs.image)).size,
        missing_media: mediaWarnings.length, closed_duplicate_tabs: closed, tab: flows.activeWorkflow.path};
})
