# OCR compression performance.

This sample comes from SWE-bench Verified · `django__django-13279` · Step 2, tool output 2 · Observation

We count text tokens with `tiktoken` using the `cl100k_base` encoding. We estimate visual tokens from the canvas dimensions below, counting one token per 32 × 32 px patch, including partial patches at the edges.

| Representation | Dimensions | Text tokens | Estimated visual tokens |
|:---|---:|---:|---:|
| [Original observation](#original-text-observation) | — | 2,219 | — |
| [Baseline image (1×)](assets/Q071-1x.png) | 1,120 × 2,003 px | — | 2,205 |
| [Compressed image (4× budget)](assets/Q071-4x.png) | **555 × 992 px** | — | **558** |

## HOC image sample

<table>
  <tr>
    <th width="50%" align="center">1×</th>
    <th width="50%" align="center">4× budget</th>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="https://raw.githubusercontent.com/xjywhu/TraceLite/main/examples/assets/Q071-1x.png"><img src="assets/Q071-1x.png" width="420" alt="Full-resolution Django search results"></a>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="https://raw.githubusercontent.com/xjywhu/TraceLite/main/examples/assets/Q071-4x.png"><img src="assets/Q071-4x.png" width="420" alt="Downsampled Django search results"></a>
    </td>
  </tr>
</table>

## Original Text Observation

```text
<returncode>0</returncode>
<output>
django/core/cache/__init__.py:94:    This allows the legacy `cache` object to be thread-safe using the new
django/core/checks/security/base.py:120:    "DEFAULT_HASHING_ALGORITHM must be 'sha1' or 'sha256'.",
django/core/checks/security/base.py:241:    if settings.DEFAULT_HASHING_ALGORITHM not in {'sha1', 'sha256'}:
django/core/management/__init__.py:163:    # Move positional args out of options to mimic legacy optparse
django/core/management/base.py:346:        # Move positional args out of options to mimic legacy optparse
django/core/signing.py:148:    legacy_algorithm = 'sha1'
django/core/signing.py:161:        self.algorithm = algorithm or settings.DEFAULT_HASHING_ALGORITHM
django/core/signing.py:166:    def _legacy_signature(self, value):
django/core/signing.py:168:        return base64_hmac(self.salt + 'signer', value, self.key, algorithm=self.legacy_algorithm)
django/core/signing.py:179:                self.legacy_algorithm and
django/core/signing.py:180:                constant_time_compare(sig, self._legacy_signature(value))
django/contrib/sessions/base_session.py:10:    def encode(self, session_dict):
django/contrib/sessions/backends/base.py:109:    def encode(self, session_dict):
django/contrib/sessions/backends/base.py:116:    def decode(self, session_data):
django/contrib/sessions/backends/base.py:120:        # exceptions similar to what _legacy_decode() does now.
django/contrib/sessions/backends/base.py:122:            return self._legacy_decode(session_data)
django/contrib/sessions/backends/base.py:124:    def _legacy_decode(self, session_data):
django/utils/baseconv.py:60:    def encode(self, i):
django/utils/baseconv.py:66:    def decode(self, s):
django/utils/translation/__init__.py:82:    A legacy compatibility wrapper for Unicode handling on Python 2.
django/utils/translation/__init__.py:99:    A legacy compatibility wrapper for Unicode handling on Python 2.
django/utils/translation/__init__.py:116:    A legacy compatibility wrapper for Unicode handling on Python 2.
django/utils/translation/__init__.py:141:    A legacy compatibility wrapper for Unicode handling on Python 2. Has been
django/utils/translation/__init__.py:209:    A legacy compatibility wrapper for Unicode handling on Python 2.
django/utils/http.py:51:    A legacy compatibility wrapper to Python's urllib.parse.quote() function.
django/utils/http.py:65:    A legacy compatibility wrapper to Python's urllib.parse.quote_plus()
django/utils/http.py:79:    A legacy compatibility wrapper to Python's urllib.parse.unquote() function.
django/utils/http.py:93:    A legacy compatibility wrapper to Python's urllib.parse.unquote_plus()
django/conf/__init__.py:30:DEFAULT_HASHING_ALGORITHM_DEPRECATED_MSG = (
django/conf/__init__.py:31:    'The DEFAULT_HASHING_ALGORITHM transitional setting is deprecated. '
django/conf/__init__.py:204:        if self.is_overridden('DEFAULT_HASHING_ALGORITHM'):
django/conf/__init__.py:205:            warnings.warn(DEFAULT_HASHING_ALGORITHM_DEPRECATED_MSG, RemovedInDjango40Warning)
django/conf/__init__.py:253:        if name == 'DEFAULT_HASHING_ALGORITHM':
django/conf/__init__.py:254:            warnings.warn(DEFAULT_HASHING_ALGORITHM_DEPRECATED_MSG, RemovedInDjango40Warning)
django/conf/global_settings.py:443:DEFAULT_HASHING_ALGORITHM = 'sha256'
django/test/client.py:222:def encode_multipart(boundary, data):
django/test/client.py:276:def encode_file(boundary, key, file):
django/db/models/options.py:443:        # For legacy reasons, the fields property should only contain forward
django/db/backends/sqlite3/base.py:37:def decoder(conv_func):
django/contrib/sessions/base_session.py:10:    def encode(self, session_dict):
django/contrib/sessions/backends/base.py:109:    def encode(self, session_dict):
django/contrib/sessions/backends/base.py:116:    def decode(self, session_data):
django/contrib/sessions/backends/base.py:120:        # exceptions similar to what _legacy_decode() does now.
django/contrib/sessions/backends/base.py:122:            return self._legacy_decode(session_data)
django/contrib/sessions/backends/base.py:124:    def _legacy_decode(self, session_data):
django/contrib/auth/hashers.py:200:    def encode(self, password, salt):
django/contrib/auth/hashers.py:209:    def decode(self, encoded):
django/contrib/auth/hashers.py:259:    def encode(self, password, salt, iterations=None):
django/contrib/auth/hashers.py:267:    def decode(self, encoded):
django/contrib/auth/hashers.py:328:    def encode(self, password, salt):
django/contrib/auth/hashers.py:342:    def decode(self, encoded):
django/contrib/auth/hashers.py:429:    def encode(self, password, salt):
django/contrib/auth/hashers.py:441:    def decode(self, encoded):
django/contrib/auth/hashers.py:505:    def encode(self, password, salt):
django/contrib/auth/hashers.py:511:    def decode(self, encoded):
django/contrib/auth/hashers.py:543:    def encode(self, password, salt):
django/contrib/auth/hashers.py:549:    def decode(self, encoded):
django/contrib/auth/hashers.py:589:    def encode(self, password, salt):
django/contrib/auth/hashers.py:594:    def decode(self, encoded):
django/contrib/auth/hashers.py:633:    def encode(self, password, salt):
django/contrib/auth/hashers.py:637:    def decode(self, encoded):
django/contrib/auth/hashers.py:673:    def encode(self, password, salt):
django/contrib/auth/hashers.py:681:    def decode(self, encoded):
django/contrib/auth/__init__.py:192:                        hasattr(user, '_legacy_get_session_auth_hash') and
django/contrib/auth/__init__.py:193:                        constant_time_compare(session_hash, user._legacy_get_session_auth_hash())
django/contrib/auth/base_user.py:124:    def _legacy_get_session_auth_hash(self):
django/contrib/auth/base_user.py:140:            algorithm=settings.DEFAULT_HASHING_ALGORITHM,
django/contrib/auth/tokens.py:21:        self.algorithm = self.algorithm or settings.DEFAULT_HASHING_ALGORITHM
django/contrib/auth/tokens.py:53:                self._make_token_with_timestamp(user, ts, legacy=True),
django/contrib/auth/tokens.py:64:    def _make_token_with_timestamp(self, user, timestamp, legacy=False):
django/contrib/auth/tokens.py:73:            # legacy argument and replace with:
django/contrib/auth/tokens.py:75:            algorithm='sha1' if legacy else self.algorithm,
django/contrib/messages/storage/cookie.py:45:    def decode(self, s, **kwargs):
django/contrib/messages/storage/cookie.py:130:    def _legacy_hash(self, value):
django/contrib/messages/storage/cookie.py:170:            decoded = self._legacy_decode(data)
django/contrib/messages/storage/cookie.py:181:    def _legacy_decode(self, data):
django/contrib/messages/storage/cookie.py:186:            if constant_time_compare(hash_, self._legacy_hash(value)):
django/contrib/contenttypes/migrations/0002_remove_content_type_name.py:4:def add_legacy_name(apps, schema_editor):
django/contrib/contenttypes/migrations/0002_remove_content_type_name.py:32:            add_legacy_name,
django/templatetags/i18n.py:434:    The "var as value" legacy format is still supported::
django/templatetags/i18n.py:466:            value = token_kwargs(remaining_bits, parser, support_legacy=True)
django/templatetags/i18n.py:471:            value = token_kwargs(remaining_bits, parser, support_legacy=True)
django/core/cache/__init__.py:94:    This allows the legacy `cache` object to be thread-safe using the new
django/core/checks/security/base.py:120:    "DEFAULT_HASHING_ALGORITHM must be 'sha1' or 'sha256'.",
django/core/checks/security/base.py:241:    if settings.DEFAULT_HASHING_ALGORITHM not in {'sha1', 'sha256'}:
django/core/management/__init__.py:163:    # Move positional args out of options to mimic legacy optparse
django/core/management/base.py:346:        # Move positional args out of options to mimic legacy optparse
django/core/signing.py:148:    legacy_algorithm = 'sha1'
django/core/signing.py:161:        self.algorithm = algorithm or settings.DEFAULT_HASHING_ALGORITHM
django/core/signing.py:166:    def _legacy_signature(self, value):
django/core/signing.py:168:        return base64_hmac(self.salt + 'signer', value, self.key, algorithm=self.legacy_algorithm)
django/core/signing.py:179:                self.legacy_algorithm and
django/core/signing.py:180:                constant_time_compare(sig, self._legacy_signature(value))
django/http/response.py:41:        # the header (required for working with legacy systems) and the header
django/http/request.py:568:            def encode(k, v):
django/http/request.py:571:            def encode(k, v):
django/template/base.py:1001:def token_kwargs(bits, parser, support_legacy=False):
django/template/base.py:1010:    `support_legacy` - if True, the legacy format ``1 as foo`` is accepted.
django/template/base.py:1022:        if not support_legacy:
django/template/loader_tags.py:307:            value = token_kwargs(remaining_bits, parser, support_legacy=False)
django/template/defaulttags.py:504:        # var and name are legacy attributes, being left in case they are used
django/template/defaulttags.py:1473:    The legacy format of ``{% with person.some_sql_method as total %}`` is
django/template/defaulttags.py:1478:    extra_context = token_kwargs(remaining_bits, parser, support_legacy=True)
</output>
```
