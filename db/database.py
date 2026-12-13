from ._core import DatabaseCoreMixin
from ._messages import DatabaseMessagesMixin
from ._ml import DatabaseMLMixin
from ._parse import DatabaseParseMixin
from ._users import DatabaseUsersMixin
from ._voice import DatabaseVoiceMixin


class Database(
    DatabaseCoreMixin,
    DatabaseUsersMixin,
    DatabaseVoiceMixin,
    DatabaseParseMixin,
    DatabaseMessagesMixin,
    DatabaseMLMixin,
):
    pass
