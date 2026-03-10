console.log('[InstantMesh] loading...');

async function _import() {

}

await _import();

let _r = 0;

(function () {
    let container = document.getElementById('instantmesh-container');

    // Add custom styles if needed
    if (container) {
        // Custom initialization code can go here
    }

    function to_gradio(v) {
        return [v, _r++];
    }

    function py2js(pyname, ...args) {
        return (args.length === 0 ? Promise.resolve() : js2py(pyname + '_args', JSON.stringify(args)))
            .then(() => {
                return new Promise(resolve => {
                    const callback_name = `instantmesh-${pyname}`;
                    globalThis[callback_name] = value => {
                        delete globalThis[callback_name];
                        resolve(value);
                    }
                    gradioApp().querySelector(`#${callback_name}_get`).click();
                });
            });
    }


    function js2py(gradio_field, value) {
        return new Promise(resolve => {
            const callback_name = `instantmesh-${gradio_field}`;

            globalThis[callback_name] = () => {

                delete globalThis[callback_name];

                const callback_after = callback_name + '_after';
                globalThis[callback_after] = () => {
                    delete globalThis[callback_after];
                    resolve();
                };

                return to_gradio(value);
            };

            gradioApp().querySelector(`#${callback_name}_set`).click();
        });
    }
})();
