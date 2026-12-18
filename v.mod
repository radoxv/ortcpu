Module {
	name: 'ortcpu'
	description: 'Optional ONNX Runtime C API CPU f64 inference provider for radoxv/ai with verified SHA-256 model integrity, static-shape fail-closed admission, quiescent teardown, and separated Lease/copy/native/RSS memory accounting'
	version: '0.1.1'
	license: 'MIT'
	author: 'Lukasz Radkiewicz'
	repo_url: 'https://github.com/radoxv/ortcpu'
	repo_branch: 'main'
	dependencies: [
		'https://github.com/radoxv/base',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/inspect',
		'https://github.com/radoxv/ai',
	]
}
