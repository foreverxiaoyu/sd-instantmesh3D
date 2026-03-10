(function () {
    if (!globalThis.instantmesh) globalThis.instantmesh = {};
    const instantmesh = globalThis.instantmesh;

    function load(cont) {
        const scripts = cont.textContent.trim().split('\n');
        const base_path = `/file=${scripts.shift()}/js`;
        cont.textContent = '';

        const df = document.createDocumentFragment();
        for (let src of scripts) {
            const script = document.createElement('script');
            script.async = true;
            script.type = 'module';
            script.src = `file=${src}`;
            df.appendChild(script);
        }

        if (!globalThis.instantmesh.imports) {
            globalThis.instantmesh.imports = {};
        }

        cont.appendChild(df);


    }

    onUiLoaded(function () {
        instantmeshImport = gradioApp().querySelector('#instantmesh-import');
        load(instantmeshImport);
    });
})();
