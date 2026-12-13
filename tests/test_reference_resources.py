"""Resource decoding and bounded parsing of large inline MLIR constants."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
PARSE = '''
import hashlib, json, sys
from scripts.utils.benchmark_backends import reference_plan, Unsupported
try:
    plan, constants = reference_plan(sys.stdin.read())
except Unsupported as error:
    print(json.dumps(dict(unsupported=str(error))))
else:
    print(json.dumps({key: dict(shape=list(value.shape), dtype=str(value.dtype),
        sha256=hashlib.sha256(value.tobytes()).hexdigest())
        for key, value in constants.items()}))
'''


def program(attributes, resources=''):
    types = [f'tensor<{count}xf32>' for _, count in attributes]
    body = '\n'.join(f'%w{i} = arith.constant {attribute} : {ty}'
                     for i, ((attribute, _), ty) in enumerate(zip(attributes, types)))
    names = ', '.join([*(f'%w{i}' for i in range(len(types))), '%time'])
    result_types = ', '.join([*types, 'i64'])
    return f'''module {{
      func.func @main() -> ({result_types}) {{
        {body}
        %time = arith.constant 0 : i64
        return {names} : {result_types}
      }}
    }}{resources}'''


class ReferenceResourceTests(unittest.TestCase):
    def parse(self, code):
        try:
            result = subprocess.run([sys.executable, '-c', PARSE], input=code,
                cwd=ROOT, capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired:
            self.fail('reference_plan exceeded 5 seconds while scanning inline constants')
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout)

    def assert_constant(self, result, key, raw, count):
        self.assertEqual(result[key], dict(shape=[count], dtype='float32',
            sha256=hashlib.sha256(raw).hexdigest()))

    def test_large_inline_hex_constant_is_bounded_and_preserves_exact_values(self):
        raw = struct.pack('<f', .25) * 16384
        result = self.parse(program([(f'dense<"0x{raw.hex()}">', 16384)]))
        self.assert_constant(result, 'c0', raw, 16384)

    def test_compact_resource_dictionary_preserves_payload_bytes(self):
        raw = struct.pack('<ff', 1.25, -.5)
        payload = (4).to_bytes(4, 'little') + raw
        resources = '\n{-# dialect_resources: { builtin: { weights.0: "0x' + payload.hex() + '" } } #-}'
        result = self.parse(program([('dense_resource<weights.0>', 2)], resources))
        self.assert_constant(result, 'c0', raw, 2)

    def test_multiline_resources_and_inline_constants_can_coexist(self):
        inline = struct.pack('<f', .125) * 16384
        first, second = struct.pack('<ff', 1.25, -.5), struct.pack('<f', -0.)
        resources = '''\n{-#
          dialect_resources: {
            builtin: {
              weight_a: "0x%s",
              weight.b: "0x%s"
            }
          }
        #-}''' % (((4).to_bytes(4, 'little') + first).hex(),
                  ((4).to_bytes(4, 'little') + second).hex())
        result = self.parse(program([(f'dense<"0x{inline.hex()}">', 16384),
            ('dense_resource<weight_a>', 2), ('dense_resource<weight.b>', 1)], resources))
        for key, raw, count in [('c0', inline, 16384), ('c1', first, 2), ('c2', second, 1)]:
            self.assert_constant(result, key, raw, count)

    def test_missing_resource_is_rejected_without_substituting_weights(self):
        result = self.parse(program([('dense_resource<missing_weights>', 2)]))
        self.assertEqual(result, dict(unsupported='Missing actual weight resource: missing_weights'))


if __name__ == '__main__':
    unittest.main()
